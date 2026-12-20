# Copyright (c) SenseTime. All Rights Reserved.

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
from __future__ import unicode_literals

import argparse
import csv
import hashlib
import logging
import os
import time
import math
import json
import random
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from torch.utils.tensorboard import SummaryWriter
from torch.nn.utils import clip_grad_norm_
from torch.utils.data.distributed import DistributedSampler

import sys 
sys.path.append(os.getcwd()) 

from nanotrack.utils.lr_scheduler import build_lr_scheduler
from nanotrack.utils.log_helper import init_log, print_speed, add_file_handler
from nanotrack.utils.distributed import  new_dist_init, DistModule, reduce_gradients,average_reduce, get_rank, get_world_size
from nanotrack.utils.model_load import (capture_rng_state, checkpoint_epoch,
                                        load_asym_backbone_imagenet,
                                        load_multiban_lite_baseline,
                                        load_pretrain, restore_from)
from nanotrack.utils.multiban_lite import (
    build_multiban_lite_optimizer, is_multiban_lite,
    prepare_multiban_lite_epoch)
from nanotrack.utils.asym import (build_asym_optimizer, is_asym_model,
                                  transfer_optimizer_state)
from nanotrack.utils.average_meter import AverageMeter
from nanotrack.utils.misc import describe, commit
from nanotrack.utils.tail_finetune import (
    ConstantTailScheduler, make_data_generator, seed_data_worker, seed_tail)
from nanotrack.utils.tail_validation import TailValidator
from nanotrack.models.model_builder import ModelBuilder
from nanotrack.datasets.dataset import BANDataset
from nanotrack.core.config import cfg

logger = logging.getLogger('global')
parser = argparse.ArgumentParser(description='nanotrack') 
parser.add_argument('--cfg', type=str, default='./models/config/config.yaml',help='configuration of tracking')
parser.add_argument('--seed', type=int, default=123456, help='random seed')
parser.add_argument('--local_rank', type=int, default=0, help='compulsory for pytorch launcer')
parser.add_argument(
    '--stop-after-epoch', type=int, default=0,
    help='Stop after this many completed epochs without changing the scheduler.')
parser.add_argument('--snapshot-dir', default='',
                    help='Override TRAIN.SNAPSHOT_DIR from the config')
parser.add_argument('--log-dir', default='',
                    help='Override TRAIN.LOG_DIR from the config')
parser.add_argument('--resume', default='',
                    help='Override TRAIN.RESUME from the config')
parser.add_argument(
    '--tail-finetune', action='store_true',
    help='Run a separate constant-LR fine-tuning stage from --resume.')
parser.add_argument(
    '--tail-epochs', type=int, default=10,
    help='Number of paired fine-tuning epochs (default: 10).')
parser.add_argument(
    '--tail-lr', type=float, default=5e-4,
    help='Constant global LR for --tail-finetune (default: 5e-4).')
parser.add_argument(
    '--tail-seed', type=int, default=654321,
    help='Shared RNG seed for --tail-finetune (default: 654321).')
parser.add_argument(
    '--tail-validate-each-epoch', action='store_true',
    help='Validate every tail checkpoint and apply AO early stopping.')
parser.add_argument('--tail-label', default='',
                    help='Experiment label used in validation reports.')
parser.add_argument('--tail-validation-dir', default='',
                    help='Directory for per-epoch validation artifacts.')
parser.add_argument('--tail-dataset', default='GOT-10k')
parser.add_argument('--tail-dataset-root', default='my_got10k')
parser.add_argument('--tail-validation-num', type=int, default=1)
parser.add_argument('--tail-min-epoch', type=int, default=70)
parser.add_argument('--tail-max-epoch', type=int, default=100)
parser.add_argument('--tail-patience', type=int, default=10)
parser.add_argument('--tail-min-delta', type=float, default=0.002)
args = parser.parse_args()


def seed_torch(seed=0):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed) 
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

def build_data_loader(start_epoch=0, stage_epochs=0, loader_seed=None):
    logger.info("build train dataset")
    # train_dataset
    configured_epochs = cfg.TRAIN.EPOCH
    if stage_epochs:
        cfg.TRAIN.EPOCH = int(stage_epochs)
    try:
        if cfg.BAN.BAN:
            train_dataset = BANDataset()
    finally:
        cfg.TRAIN.EPOCH = configured_epochs
    logger.info("build dataset done")

    full_dataset_length = len(train_dataset)
    epoch_count = int(stage_epochs) if stage_epochs else cfg.TRAIN.EPOCH
    samples_per_epoch = full_dataset_length // epoch_count
    offset = 0 if stage_epochs else start_epoch * samples_per_epoch
    if offset:
        train_dataset = Subset(
            train_dataset, range(offset, full_dataset_length))

    train_sampler = None
    if get_world_size() > 1:
        sampler_kwargs = {}
        if loader_seed is not None:
            sampler_kwargs['seed'] = int(loader_seed)
        train_sampler = DistributedSampler(train_dataset, **sampler_kwargs)
    generator = None
    worker_init_fn = None
    if loader_seed is not None:
        generator = make_data_generator(loader_seed, get_rank())
        worker_init_fn = seed_data_worker
    train_loader = DataLoader(train_dataset,
                              batch_size=cfg.TRAIN.BATCH_SIZE,
                              num_workers=cfg.TRAIN.NUM_WORKERS,
                              pin_memory=True,
                              sampler=train_sampler,
                              generator=generator,
                              worker_init_fn=worker_init_fn)
    if get_rank() == 0:
        print("==== DATASET DEBUG ====")
        print("dataset length (remaining/full):", len(train_dataset),
              full_dataset_length)
        print("train_loader length:", len(train_loader))
        print("batch size:", cfg.TRAIN.BATCH_SIZE)
        print("stage epochs:", epoch_count)
        print("target completed epochs:", cfg.TRAIN.EPOCH)
        print("remaining optimizer steps:", len(train_loader))
        debug_dataset = getattr(train_dataset, 'dataset', train_dataset)
        for sub in getattr(debug_dataset, 'all_dataset', []):
            print(
                getattr(sub, 'name', type(sub).__name__),
                "videos:", getattr(sub, 'num', 'unknown'),
                "num_use:", getattr(sub, 'num_use', 'unknown'),
                "start_idx:", getattr(sub, 'start_idx', 'unknown')
            )
        print("=======================")
    batches_per_epoch = samples_per_epoch // \
        (cfg.TRAIN.BATCH_SIZE * get_world_size())
    return train_loader, batches_per_epoch

def build_opt_lr(model, current_epoch=0):
    if is_multiban_lite(model):
        optimizer = build_multiban_lite_optimizer(
            model, cfg.TRAIN.BASE_LR, cfg.TRAIN.MOMENTUM,
            cfg.TRAIN.WEIGHT_DECAY)
        lr_scheduler = build_lr_scheduler(
            optimizer, epochs=cfg.TRAIN.EPOCH)
        lr_scheduler.step(current_epoch)
        return optimizer, lr_scheduler

    if is_asym_model(model):
        optimizer = build_asym_optimizer(
            model, cfg.TRAIN.BASE_LR, cfg.BACKBONE.LAYERS_LR,
            cfg.BACKBONE.TRAIN_EPOCH, current_epoch,
            cfg.TRAIN.MOMENTUM, cfg.TRAIN.WEIGHT_DECAY)
        lr_scheduler = build_lr_scheduler(
            optimizer, epochs=cfg.TRAIN.EPOCH)
        lr_scheduler.step(current_epoch)
        return optimizer, lr_scheduler

    for param in model.backbone.parameters():
        param.requires_grad = False
    for m in model.backbone.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()
    if current_epoch >= cfg.BACKBONE.TRAIN_EPOCH:
        for layer in cfg.BACKBONE.TRAIN_LAYERS:
            for param in getattr(model.backbone, layer).parameters():
                param.requires_grad = True
            for m in getattr(model.backbone, layer).modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.train()

    trainable_params = []
    trainable_params += [{'params': filter(lambda x: x.requires_grad,
                                           model.backbone.parameters()),
                          'lr': cfg.BACKBONE.LAYERS_LR * cfg.TRAIN.BASE_LR}]

    if cfg.ADJUST.ADJUST:
        trainable_params += [{'params': model.neck.parameters(),
                              'lr': cfg.TRAIN.BASE_LR}]

    trainable_params += [{'params': model.ban_head.parameters(),
                          'lr': cfg.TRAIN.BASE_LR}]

    optimizer = torch.optim.SGD(trainable_params,
                                momentum=cfg.TRAIN.MOMENTUM,
                                weight_decay=cfg.TRAIN.WEIGHT_DECAY)

    lr_scheduler = build_lr_scheduler(optimizer, epochs=cfg.TRAIN.EPOCH)
    lr_scheduler.step(current_epoch)
    return optimizer, lr_scheduler


def log_grads(model, tb_writer, tb_index):
    def weights_grads(model):
        grad = {}
        weights = {}
        for name, param in model.named_parameters():
            if param.grad is not None:
                grad[name] = param.grad
                weights[name] = param.data 
        return grad, weights

    grad, weights = weights_grads(model)
    feature_norm, head_norm = 0, 0
    for k, g in grad.items():
        _norm = g.data.norm(2)
        weight = weights[k]
        w_norm = weight.norm(2)
        if 'feature' in k:
            feature_norm += _norm ** 2
        else:
            head_norm += _norm ** 2

        tb_writer.add_scalar('grad_all/'+k.replace('.', '/'),
                             _norm, tb_index)
        tb_writer.add_scalar('weight_all/'+k.replace('.', '/'),
                             w_norm, tb_index)
        tb_writer.add_scalar('w-g/'+k.replace('.', '/'),
                             w_norm/(1e-20 + _norm), tb_index)
    tot_norm = feature_norm + head_norm
    tot_norm = tot_norm ** 0.5
    feature_norm = feature_norm ** 0.5
    head_norm = head_norm ** 0.5

    tb_writer.add_scalar('grad/tot', tot_norm, tb_index)
    tb_writer.add_scalar('grad/feature', feature_norm, tb_index)
    tb_writer.add_scalar('grad/head', head_norm, tb_index)


def log_multiban_diagnostics(model, tb_writer, tb_index):
    diagnostics = model.multiban_diagnostics()
    if not diagnostics:
        return {}

    for name, value in diagnostics.items():
        if name in ('cls_weights', 'loc_weights'):
            for index, weight in enumerate(value):
                tb_writer.add_scalar(
                    'multiban/{}/branch{}'.format(name, index),
                    weight.detach(), tb_index)
        elif torch.is_tensor(value) and value.numel() == 1:
            tb_writer.add_scalar(
                'multiban/{}'.format(name), value.detach(), tb_index)

    branch_norms = []
    for branch in model.ban_head.branches:
        squared_norm = None
        for param in branch.parameters():
            if param.grad is None:
                continue
            value = param.grad.detach().float().norm(2).pow(2)
            squared_norm = value if squared_norm is None else \
                squared_norm + value
        if squared_norm is None:
            branch_norms.append(None)
        else:
            branch_norms.append(squared_norm.sqrt())

    total_branch_norm = sum(
        (norm for norm in branch_norms if norm is not None),
        torch.tensor(0.0, device=next(model.parameters()).device))
    for index, norm in enumerate(branch_norms):
        if norm is None:
            continue
        tb_writer.add_scalar(
            'multiban/grad_norm/branch{}'.format(index), norm, tb_index)
        tb_writer.add_scalar(
            'multiban/grad_share/branch{}'.format(index),
            norm / total_branch_norm.clamp_min(1e-20), tb_index)

    metrics = {}
    for index, norm in enumerate(branch_norms):
        if norm is not None:
            metrics['branch{}_grad_norm'.format(index)] = norm.item()
            metrics['branch{}_grad_share'.format(index)] = (
                norm / total_branch_norm.clamp_min(1e-20)).item()

    if hasattr(model, 'neck') and hasattr(model.neck, 'downsample2'):
        squared_norm = None
        for param in model.neck.downsample2.parameters():
            if param.grad is None:
                continue
            value = param.grad.detach().float().norm(2).pow(2)
            squared_norm = value if squared_norm is None else \
                squared_norm + value
        if squared_norm is not None:
            adapter_norm = squared_norm.sqrt()
            metrics['adapter_grad_norm'] = adapter_norm.item()
            tb_writer.add_scalar(
                'multiban/grad_norm/adapter', adapter_norm, tb_index)

    for name in ('cls_fusion_logits', 'loc_fusion_logits'):
        param = getattr(model.ban_head, name)
        if param.grad is not None:
            metrics['{}_grad_norm'.format(name)] = \
                param.grad.detach().float().norm(2).item()
            tb_writer.add_scalar(
                'multiban/grad_norm/{}'.format(name),
                param.grad.detach().float().norm(2), tb_index)
    return metrics


def log_et_diagnostics(model, tb_writer, tb_index):
    for name, value in model.et_diagnostics().items():
        if torch.is_tensor(value) and value.numel() == 1:
            tb_writer.add_scalar(
                'et/{}'.format(name), value.detach(), tb_index)
            if name.endswith('attention_entropy') and value.item() >= 0.99:
                logger.warning(
                    '%s normalized attention entropy is %.6f at step %d',
                    name, value.item(), tb_index)
            if name.endswith('attention_entropy') and value.item() <= 0.01:
                logger.warning(
                    '%s attention is saturated (entropy %.6f) at step %d',
                    name, value.item(), tb_index)
            if name.endswith('scaled_modulation_ratio') and \
                    value.item() >= 0.5:
                logger.warning(
                    '%s is large (%.6f) at step %d; residual explosion '
                    'starts near 1.0', name, value.item(), tb_index)


def write_training_metrics_csv(csv_path, rows):
    if not rows:
        return

    metric_names = []
    for row in rows:
        for key in row:
            if key not in ("epoch", "iterations", "lr") and key not in metric_names:
                metric_names.append(key)

    fieldnames = ["epoch", "iterations", "lr"] + metric_names
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def read_training_metrics_csv(csv_path):
    if not os.path.isfile(csv_path):
        return []
    with open(csv_path, newline="", encoding="utf-8") as csv_file:
        return list(csv.DictReader(csv_file))


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def train(train_loader, num_per_epoch, model, optimizer, lr_scheduler,
          tb_writer, scaler, device, stop_after_epoch=0,
          tail_context=None, tail_validator=None):
    cur_lr = lr_scheduler.get_cur_lr()
    rank = get_rank()
    average_meter = AverageMeter()
    epoch_meter = AverageMeter(num=-1)
    training_csv_path = os.path.join(cfg.TRAIN.LOG_DIR,
                                     "training_metrics.csv")
    training_rows = read_training_metrics_csv(training_csv_path) \
        if rank == 0 else []
    amp_enabled = scaler.is_enabled()
    tb_interval = max(1, cfg.TRAIN.TENSORBOARD_INTERVAL)
    timing_interval = max(1, cfg.TRAIN.TIMING_INTERVAL)
    wall_iter_time = None
    timing_steps = 0

    def save_epoch_metrics(epoch, epoch_iter_count, lr_value):
        if rank != 0 or epoch_iter_count == 0:
            return
        row = {
            "epoch": epoch + 1,
            "iterations": epoch_iter_count,
            "lr": lr_value,
        }
        for key in sorted(epoch_meter.sum.keys()):
            row[key] = epoch_meter.avg(key)
        if device.type == 'cuda':
            row['peak_vram_mb'] = \
                torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
            torch.cuda.reset_peak_memory_stats(device)

        training_rows[:] = [
            old for old in training_rows
            if int(old['epoch']) != epoch + 1]
        training_rows.append(row)
        training_rows.sort(key=lambda value: int(value['epoch']))
        write_training_metrics_csv(training_csv_path, training_rows)
        logger.info("saved training metrics csv: {}".format(
            training_csv_path))

    def save_checkpoint(completed_epochs):
        if rank != 0:
            return
        checkpoint = {
            'epoch': completed_epochs,
            'seed': args.tail_seed if tail_context else args.seed,
            'config_path': os.path.abspath(args.cfg),
            'state_dict': model.module.state_dict(),
            'optimizer': optimizer.state_dict(),
            'lr_scheduler': lr_scheduler.state_dict(),
            'scaler': scaler.state_dict(),
            'rng_state': capture_rng_state(),
        }
        if tail_context:
            checkpoint['training_stage'] = 'constant_lr_tail'
            checkpoint['tail'] = {
                **tail_context,
                'step': completed_epochs - tail_context['source_epoch'],
            }
        checkpoint_path = os.path.join(
            cfg.TRAIN.SNAPSHOT_DIR,
            'checkpoint_e{}.pth'.format(completed_epochs))
        torch.save(checkpoint, checkpoint_path)
        logger.info('saved checkpoint: {}'.format(checkpoint_path))
        return checkpoint_path

    def is_valid_number(value):
        return not (math.isnan(value) or math.isinf(value) or value > 1e4)

    start_epoch = cfg.TRAIN.START_EPOCH
    if not os.path.exists(cfg.TRAIN.SNAPSHOT_DIR) and rank == 0:
        os.makedirs(cfg.TRAIN.SNAPSHOT_DIR)
    if stop_after_epoch and start_epoch >= stop_after_epoch:
        logger.info('checkpoint already contains %d completed epochs',
                    start_epoch)
        return

    logger.info("model\n{}".format(describe(model.module)))
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    # RNG restoration happens in main before this iterator is constructed.
    data_iterator = iter(train_loader)
    end = time.time()
    timing_start = end
    explosive_ratio_steps = 0
    for epoch in range(start_epoch, cfg.TRAIN.EPOCH):
        epoch_meter.reset()
        epoch_iter_count = 0
        multiban_lite_training = is_multiban_lite(model.module)
        if multiban_lite_training:
            # Restore train mode first, then immediately re-apply the stage so
            # frozen backbone/F9 BatchNorm layers stay in eval mode.
            model.train()
            cur_lr = prepare_multiban_lite_epoch(
                model.module, optimizer, lr_scheduler, epoch)
        elif hasattr(model.module.ban_head, 'set_epoch'):
            model.module.ban_head.set_epoch(epoch)
        logger.info('epoch: {}'.format(epoch + 1))
        for group_index, param_group in enumerate(optimizer.param_groups):
            logger.info('epoch {} lr {}'.format(
                epoch + 1, param_group['lr']))
            if rank == 0:
                tb_writer.add_scalar(
                    'lr/group{}'.format(group_index + 1),
                    param_group['lr'], epoch * num_per_epoch)

        for epoch_idx in range(num_per_epoch):
            try:
                data = next(data_iterator)
            except StopIteration:
                raise RuntimeError(
                    'DataLoader ended before epoch {} batch {}'.format(
                        epoch + 1, epoch_idx + 1))

            tb_idx = epoch * num_per_epoch + epoch_idx
            should_log_tb = (tb_idx + 1) % tb_interval == 0
            data_time = average_reduce(time.time() - end)
            if rank == 0 and should_log_tb:
                tb_writer.add_scalar('time/data', data_time, tb_idx)

            with torch.amp.autocast(device_type=device.type,
                                    enabled=amp_enabled):
                model.module.collect_multiban_diagnostics = bool(
                    rank == 0 and should_log_tb)
                outputs = model(data)
                loss = outputs['total_loss']

            multiban_grad_metrics = {}
            loss_value = loss.detach().item()
            if is_asym_model(model.module):
                explosive_ratios = {
                    key: value.detach().float().item()
                    for key, value in outputs.items()
                    if key.endswith('scaled_modulation_ratio') and
                    torch.is_tensor(value) and value.numel() == 1 and
                    value.detach().float().item() >= 5.0
                }
                if explosive_ratios:
                    explosive_ratio_steps += 1
                    logger.warning(
                        'explosive Asym residual %d/3 at epoch %d, batch '
                        '%d: %s', explosive_ratio_steps, epoch + 1,
                        epoch_idx + 1, explosive_ratios)
                    if explosive_ratio_steps >= 3:
                        raise FloatingPointError(
                            'explosive Asym residual for three consecutive '
                            'steps at epoch {}, batch {}: {}'.format(
                                epoch + 1, epoch_idx + 1,
                                explosive_ratios))
                else:
                    explosive_ratio_steps = 0
            if is_asym_model(model.module) and not math.isfinite(loss_value):
                diagnostics = {
                    key: value.detach().float().item()
                    for key, value in outputs.items()
                    if torch.is_tensor(value) and value.numel() == 1
                }
                raise FloatingPointError(
                    'non-finite Asym loss at epoch {}, batch {}: {}'.format(
                        epoch + 1, epoch_idx + 1, diagnostics))
            if is_valid_number(loss_value):
                optimizer.zero_grad()
                scaler.scale(loss).backward()
                reduce_gradients(model)
                scaler.unscale_(optimizer)

                if rank == 0 and should_log_tb:
                    log_et_diagnostics(model.module, tb_writer, tb_idx)
                    if cfg.TRAIN.LOG_GRADS:
                        log_grads(model.module, tb_writer, tb_idx)
                        multiban_grad_metrics = log_multiban_diagnostics(
                            model.module, tb_writer, tb_idx)

                clip_grad_norm_(model.parameters(), cfg.TRAIN.GRAD_CLIP)
                scaler.step(optimizer)
                scaler.update()

            batch_time = time.time() - end
            batch_info = {
                'batch_time': average_reduce(batch_time),
                'data_time': average_reduce(data_time),
            }
            for key, value in sorted(outputs.items()):
                batch_info[key] = average_reduce(value.data.item())
            batch_info.update(multiban_grad_metrics)
            average_meter.update(**batch_info)
            epoch_meter.update(**batch_info)
            epoch_iter_count += 1

            timing_steps += 1
            if timing_steps >= timing_interval:
                if device.type == 'cuda':
                    torch.cuda.synchronize(device)
                timing_end = time.time()
                wall_iter_time = (timing_end - timing_start) / timing_steps
                timing_start = timing_end
                timing_steps = 0
                batch_info['wall_iter_time'] = wall_iter_time
                average_meter.update(wall_iter_time=wall_iter_time)
                epoch_meter.update(wall_iter_time=wall_iter_time)

            if rank == 0 and should_log_tb:
                for key, value in batch_info.items():
                    tb_writer.add_scalar(key, value, tb_idx)

            if rank == 0 and (epoch_idx + 1) % cfg.TRAIN.PRINT_FREQ == 0:
                info = "Epoch: [{}][{}/{}] lr: {:.6f}\n".format(
                    epoch + 1, epoch_idx + 1, num_per_epoch, cur_lr)
                for index, key in enumerate(batch_info):
                    if index % 2 == 0:
                        info += ("\t{:s}\t").format(
                            getattr(average_meter, key))
                    else:
                        info += ("{:s}\n").format(
                            getattr(average_meter, key))
                logger.info(info)
                print_speed(
                    tb_idx + 1,
                    wall_iter_time or average_meter.batch_time.avg,
                    cfg.TRAIN.EPOCH * num_per_epoch)
            end = time.time()

        save_epoch_metrics(epoch, epoch_iter_count, cur_lr)
        completed_epochs = epoch + 1

        # A checkpoint is fully ready to execute the next epoch immediately.
        if completed_epochs < cfg.TRAIN.EPOCH and \
                not multiban_lite_training:
            if cfg.BACKBONE.TRAIN_EPOCH == completed_epochs:
                logger.info('start training backbone.')
                previous_optimizer = optimizer
                optimizer, lr_scheduler = build_opt_lr(
                    model.module, completed_epochs)
                # Preserve momentum/history for already-trained neck/head
                # parameters while adding the newly unfrozen backbone.
                transfer_optimizer_state(previous_optimizer, optimizer)
                logger.info("model\n{}".format(describe(model.module)))
            else:
                lr_scheduler.step(completed_epochs)
            cur_lr = lr_scheduler.get_cur_lr()

        checkpoint_path = save_checkpoint(completed_epochs)
        if tail_validator is not None:
            optimizer.zero_grad(set_to_none=True)
            if device.type == 'cuda':
                torch.cuda.empty_cache()
            decision = tail_validator.validate(
                completed_epochs, checkpoint_path)
            if decision['stop']:
                logger.info(
                    'tail early stopping after e%d (%s); selected e%d '
                    'with AO %.6f and SR %.6f',
                    completed_epochs, decision['stop_reason'],
                    decision['best']['epoch'], decision['best']['ao'],
                    decision['best']['sr'])
                return
        if stop_after_epoch and completed_epochs >= stop_after_epoch:
            logger.info(
                'stopping after {} completed epochs; scheduler remains '
                'configured for {} epochs'.format(
                    completed_epochs, cfg.TRAIN.EPOCH))
            return


def main():
    
    rank, world_size = new_dist_init()
    
    logger.info("init done")

    # load cfg
    cfg.merge_from_file(args.cfg)
    if args.snapshot_dir:
        cfg.TRAIN.SNAPSHOT_DIR = args.snapshot_dir
    if args.log_dir:
        cfg.TRAIN.LOG_DIR = args.log_dir
    if args.resume:
        cfg.TRAIN.RESUME = args.resume
    if args.tail_finetune:
        if not cfg.TRAIN.RESUME:
            raise ValueError('--tail-finetune requires --resume')
        if args.tail_epochs < 1:
            raise ValueError('--tail-epochs must be positive')
        if args.tail_lr <= 0:
            raise ValueError('--tail-lr must be positive')
    if args.tail_validate_each_epoch:
        if not args.tail_finetune:
            raise ValueError(
                '--tail-validate-each-epoch requires --tail-finetune')
        if args.tail_min_epoch < 1 or \
                args.tail_max_epoch < args.tail_min_epoch:
            raise ValueError('invalid --tail-min-epoch/--tail-max-epoch')
        if args.tail_patience < 1 or args.tail_min_delta < 0:
            raise ValueError(
                '--tail-patience must be positive and '
                '--tail-min-delta nonnegative')
        if args.tail_validation_num < 1:
            raise ValueError('--tail-validation-num must be positive')
    if cfg.TRAIN.RESUME:
        assert os.path.isfile(cfg.TRAIN.RESUME), \
            '{} is not a valid file.'.format(cfg.TRAIN.RESUME)
        cfg.TRAIN.START_EPOCH = checkpoint_epoch(cfg.TRAIN.RESUME)
    tail_context = None
    if args.tail_finetune:
        source_checkpoint = os.path.abspath(cfg.TRAIN.RESUME)
        source_epoch = int(cfg.TRAIN.START_EPOCH)
        if os.path.abspath(cfg.TRAIN.SNAPSHOT_DIR) == \
                os.path.dirname(source_checkpoint):
            raise ValueError(
                'tail checkpoints must use a new --snapshot-dir')
        tail_epochs = args.tail_epochs
        if args.tail_validate_each_epoch:
            if args.tail_max_epoch <= source_epoch:
                raise ValueError(
                    '--tail-max-epoch must be after source epoch {}'.format(
                        source_epoch))
            tail_epochs = args.tail_max_epoch - source_epoch
        cfg.TRAIN.EPOCH = source_epoch + tail_epochs
        tail_context = {
            'source_checkpoint': source_checkpoint,
            'source_checkpoint_sha256': file_sha256(source_checkpoint),
            'source_epoch': source_epoch,
            'epochs': tail_epochs,
            'global_lr': args.tail_lr,
            'seed': args.tail_seed,
        }
        if args.tail_validate_each_epoch:
            tail_context['validation'] = {
                'dataset': args.tail_dataset,
                'dataset_root': os.path.abspath(args.tail_dataset_root),
                'min_epoch': args.tail_min_epoch,
                'max_epoch': args.tail_max_epoch,
                'patience': args.tail_patience,
                'min_delta_ao': args.tail_min_delta,
            }
    if rank == 0:
        if not os.path.exists(cfg.TRAIN.LOG_DIR):
            os.makedirs(cfg.TRAIN.LOG_DIR)
        init_log('global', logging.INFO)
        if cfg.TRAIN.LOG_DIR:
            add_file_handler('global',
                             os.path.join(cfg.TRAIN.LOG_DIR, 'logs.txt'),
                             logging.INFO)

        logger.info("Version Information: \n{}\n".format(commit()))
        logger.info("config \n{}".format(json.dumps(cfg, indent=4)))
        manifest_path = os.path.join(
            cfg.TRAIN.LOG_DIR, 'experiment_manifest.json')
        with open(manifest_path, 'w', encoding='utf-8') as manifest_file:
            json.dump({
                'config_path': os.path.abspath(args.cfg),
                'resolved_config': cfg,
                'seed': args.tail_seed if tail_context else args.seed,
                'resume': cfg.TRAIN.RESUME or None,
                'training_stage': (
                    'constant_lr_tail' if tail_context else 'training'),
                'tail': tail_context,
            }, manifest_file, indent=2)
        logger.info('saved experiment manifest: %s', manifest_path)

    cfg.CUDA = cfg.CUDA and torch.cuda.is_available()
    device = torch.device('cuda' if cfg.CUDA else 'cpu')
    torch.backends.cudnn.benchmark = bool(
        cfg.CUDA and cfg.TRAIN.CUDNN_BENCHMARK and not tail_context)
    torch.backends.cudnn.deterministic = not torch.backends.cudnn.benchmark
    logger.info("training device: {}".format(device))
    logger.info("AMP: {}, cuDNN benchmark: {}, TensorBoard interval: {}, "
                "timing interval: {}, non-blocking transfer: {}".format(
                    bool(cfg.CUDA and cfg.TRAIN.AMP),
                    torch.backends.cudnn.benchmark,
                    cfg.TRAIN.TENSORBOARD_INTERVAL,
                    cfg.TRAIN.TIMING_INTERVAL,
                    bool(cfg.CUDA and cfg.TRAIN.NON_BLOCKING)))
    model = ModelBuilder().to(device).train()
    scaler = torch.amp.GradScaler('cuda',
                                  enabled=bool(cfg.CUDA and cfg.TRAIN.AMP))

    if cfg.BACKBONE.PRETRAINED:
        cur_path = os.path.dirname(os.path.realpath(__file__))
        backbone_path = os.path.join(cur_path, '../', cfg.BACKBONE.PRETRAINED)
        if is_asym_model(model):
            load_asym_backbone_imagenet(
                model.backbone, backbone_path,
                baseline_kwargs=dict(cfg.BACKBONE.KWARGS),
                audit_path=os.path.join(
                    cfg.TRAIN.LOG_DIR, 'imagenet_load_audit.json')
                if rank == 0 else '')
        else:
            load_pretrain(model.backbone, backbone_path)

    if rank == 0 and cfg.TRAIN.LOG_DIR:
        tb_writer = SummaryWriter(cfg.TRAIN.LOG_DIR)
    else:
        tb_writer = None

    if not tail_context:
        train_loader, num_per_epoch = build_data_loader(
            cfg.TRAIN.START_EPOCH)

    optimizer, lr_scheduler = build_opt_lr(
        model, cfg.TRAIN.START_EPOCH)

    if cfg.TRAIN.RESUME:
        logger.info("resume from {}".format(cfg.TRAIN.RESUME))
        model, optimizer, cfg.TRAIN.START_EPOCH = \
            restore_from(
                model, optimizer, cfg.TRAIN.RESUME, scaler=scaler,
                lr_scheduler=None if tail_context else lr_scheduler,
                restore_rng=not bool(tail_context),
                fallback_seed=args.tail_seed if tail_context else args.seed)

    # load pretrain
    elif cfg.TRAIN.BASELINE_PRETRAINED:
        load_multiban_lite_baseline(
            model, cfg.TRAIN.BASELINE_PRETRAINED)
    elif cfg.TRAIN.PRETRAINED:
        load_pretrain(model, cfg.TRAIN.PRETRAINED)

    if tail_context:
        seed_tail(args.tail_seed)
        lr_scheduler = ConstantTailScheduler(
            optimizer, global_lr=args.tail_lr,
            base_lr=cfg.TRAIN.BASE_LR,
            last_epoch=cfg.TRAIN.START_EPOCH)
        train_loader, num_per_epoch = build_data_loader(
            stage_epochs=tail_context['epochs'],
            loader_seed=args.tail_seed)
        logger.info(
            'constant-LR tail: source epoch %d, steps %d, global LR %.8f, '
            'seed %d',
            tail_context['source_epoch'], tail_context['epochs'],
            args.tail_lr, args.tail_seed)
    dist_model = DistModule(model)
    tail_validator = None
    if args.tail_validate_each_epoch and rank == 0:
        label = args.tail_label or os.path.splitext(
            os.path.basename(args.cfg))[0]
        validation_dir = args.tail_validation_dir or os.path.join(
            os.path.dirname(cfg.TRAIN.LOG_DIR), 'validation')
        repository_root = os.path.abspath(os.path.join(
            os.path.dirname(__file__), os.pardir))
        tail_validator = TailValidator(
            repository_root=repository_root,
            label=label,
            config_path=args.cfg,
            dataset=args.tail_dataset,
            dataset_root=args.tail_dataset_root,
            output_dir=validation_dir,
            min_epoch=args.tail_min_epoch,
            max_epoch=args.tail_max_epoch,
            patience=args.tail_patience,
            min_delta=args.tail_min_delta,
            num=args.tail_validation_num)

    logger.info(lr_scheduler)
    logger.info("model prepare done")

    # start training
    train(train_loader, num_per_epoch, dist_model, optimizer, lr_scheduler,
          tb_writer, scaler, device,
          stop_after_epoch=args.stop_after_epoch,
          tail_context=tail_context,
          tail_validator=tail_validator)
    if tb_writer is not None:
        tb_writer.close()

if __name__ == '__main__':
    seed_torch(args.seed)
    main()
