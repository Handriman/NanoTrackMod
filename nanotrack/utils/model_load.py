# Copyright (c) SenseTime. All Rights Reserved.

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
from __future__ import unicode_literals

import json
import logging
import os
import random

import numpy as np

import torch 

logger = logging.getLogger('global')

def check_keys(model, pretrained_state_dict):
    ckpt_keys = set(pretrained_state_dict.keys())
    model_keys = set(model.state_dict().keys())
    used_pretrained_keys = model_keys & ckpt_keys
    unused_pretrained_keys = ckpt_keys - model_keys
    missing_keys = model_keys - ckpt_keys
    # filter 'num_batches_tracked'
    missing_keys = [x for x in missing_keys
                    if not x.endswith('num_batches_tracked')]
    if len(missing_keys) > 0:
        logger.info('[Warning] missing keys: {}'.format(missing_keys))
        logger.info('missing keys:{}'.format(len(missing_keys)))
    if len(unused_pretrained_keys) > 0:
        logger.info('[Warning] unused_pretrained_keys: {}'.format(
            unused_pretrained_keys))
        logger.info('unused checkpoint keys:{}'.format(
            len(unused_pretrained_keys)))
    logger.info('used keys:{}'.format(len(used_pretrained_keys)))
    assert len(used_pretrained_keys) > 0, \
        'load NONE from pretrained checkpoint'
    return True

def remove_prefix(state_dict, prefix):
    ''' Old style model is stored with all names of parameters
    share common prefix 'module.' '''
    logger.info('remove prefix \'{}\''.format(prefix))
    f = lambda x: x.split(prefix, 1)[-1] if x.startswith(prefix) else x
    return {f(key): value for key, value in state_dict.items()}

def load_pretrain(model, pretrained_path):
    """Load a trusted project checkpoint, including training metadata.

    NanoTrack snapshots contain NumPy RNG state in addition to tensors.  Such
    snapshots cannot be opened by the ``weights_only=True`` default used by
    PyTorch 2.6 and newer, so the legacy full-checkpoint mode is intentional.
    Callers must only pass checkpoints from a trusted source.
    """
    logger.info('load pretrained model from {}'.format(pretrained_path))
    
    device = torch.device('cuda' if torch.cuda.is_available()  else 'cpu')
    pretrained_dict = torch.load(pretrained_path,
        map_location=lambda storage, loc: storage, weights_only=False)
    
    #device = torch.cuda.current_device()
    # pretrained_dict = torch.load(pretrained_path,
    #     map_location=lambda storage, loc: storage.cuda(device))
    
    if "state_dict" in pretrained_dict.keys():
        pretrained_dict = remove_prefix(pretrained_dict['state_dict'],
                                        'module.')
    else:
        pretrained_dict = remove_prefix(pretrained_dict, 'module.')

    try:
        check_keys(model, pretrained_dict)
    except:
        logger.info('[Warning]: using pretrain as features.\
                Adding "features." as prefix')
        new_dict = {}
        for k, v in pretrained_dict.items():
            k = 'features.' + k
            new_dict[k] = v
        pretrained_dict = new_dict
        check_keys(model, pretrained_dict)
    model.load_state_dict(pretrained_dict, strict=False)
    return model


def _checkpoint_state_dict(pretrained_path):
    checkpoint = torch.load(pretrained_path, map_location='cpu')
    state_dict = checkpoint.get('state_dict', checkpoint)
    return remove_prefix(state_dict, 'module.')


def _audited_load(model, state_dict):
    model_state = model.state_dict()
    checkpoint_keys = set(state_dict)
    model_keys = set(model_state)
    shared = checkpoint_keys & model_keys
    shape_mismatch = []
    loaded = []
    for key in sorted(shared):
        if tuple(model_state[key].shape) == tuple(state_dict[key].shape):
            loaded.append(key)
        else:
            shape_mismatch.append({
                'key': key,
                'model_shape': list(model_state[key].shape),
                'checkpoint_shape': list(state_dict[key].shape),
            })
    model.load_state_dict(
        {key: state_dict[key] for key in loaded}, strict=False)
    return {
        'loaded': loaded,
        'missing': sorted(model_keys - set(loaded)),
        'unused': sorted(checkpoint_keys - model_keys),
        'shape_mismatch': shape_mismatch,
    }


def load_asym_backbone_imagenet(model, pretrained_path, baseline_kwargs=None,
                                audit_path=''):
    """Differentially audit and load an Asym backbone against the baseline."""
    from nanotrack.models.backbone.mobile_v3 import mobilenetv3_small_v3

    if not getattr(model, 'is_template_conditioned', False):
        raise TypeError('ImageNet differential audit requires an Asym backbone')
    baseline_kwargs = dict(baseline_kwargs or {})
    for asym_only in ('query_dim', 'num_heads', 'alpha_init',
                      'qk_init_scale', 'qk_lr_mult', 'alpha_lr_mult'):
        baseline_kwargs.pop(asym_only, None)

    # One normalized dictionary and one loader initialize both backbones.
    state_dict = _checkpoint_state_dict(pretrained_path)
    baseline = mobilenetv3_small_v3(**baseline_kwargs)
    baseline_result = _audited_load(baseline, state_dict)
    asym_result = _audited_load(model, state_dict)

    baseline_state = baseline.state_dict()
    asym_state = model.state_dict()
    baseline_features = {
        key for key in baseline_state if key.startswith('features.')}
    asym_features = {
        key for key in asym_state if key.startswith('features.')}
    common_features = baseline_features & asym_features
    baseline_loaded_features = {
        key for key in baseline_result['loaded'] if key.startswith('features.')}
    asym_loaded_features = {
        key for key in asym_result['loaded'] if key.startswith('features.')}
    expected_asym_missing = {
        key for key in asym_state
        if key.startswith('mod8.') or key.startswith('mod9.')}

    errors = []
    if baseline_result['shape_mismatch']:
        errors.append('baseline has shape-mismatch keys')
    if asym_result['shape_mismatch']:
        errors.append('Asym has shape-mismatch keys')
    if baseline_result['missing']:
        errors.append('baseline has missing model keys')
    if set(asym_result['unused']) != set(baseline_result['unused']):
        errors.append('Asym unused checkpoint tail differs from baseline')
    if baseline_features != asym_features:
        errors.append('baseline and Asym features.* key spaces differ')
    if baseline_loaded_features != asym_loaded_features:
        errors.append('baseline and Asym loaded features.* sets differ')
    if len(baseline_loaded_features) != len(asym_loaded_features):
        errors.append('loaded common features.* tensor counts differ')
    if set(asym_result['missing']) != expected_asym_missing:
        extra = sorted(set(asym_result['missing']) - expected_asym_missing)
        absent = sorted(expected_asym_missing - set(asym_result['missing']))
        errors.append(
            'unexpected Asym missing keys: extra={}, absent={}'.format(
                extra, absent))

    feature_value_mismatches = []
    feature_shape_mismatches = []
    for key in sorted(common_features):
        if tuple(baseline_state[key].shape) != tuple(asym_state[key].shape):
            feature_shape_mismatches.append(key)
        elif key in baseline_loaded_features:
            # Training constructs the target model on CUDA before loading the
            # ImageNet checkpoint, while the differential baseline deliberately
            # stays on CPU to avoid doubling GPU memory.  Compare canonical CPU
            # copies so the audit remains device-independent.
            baseline_value = baseline_state[key].detach().cpu()
            asym_value = asym_state[key].detach().cpu()
            if not torch.equal(baseline_value, asym_value):
                feature_value_mismatches.append(key)
    if feature_shape_mismatches:
        errors.append('common features.* shapes differ')
    if feature_value_mismatches:
        errors.append('loaded common features.* values differ')

    report = {
        'checkpoint': os.path.abspath(pretrained_path),
        'baseline': baseline_result,
        'asym': asym_result,
        'validation': {
            'passed': not errors,
            'errors': errors,
            'expected_asym_missing': sorted(expected_asym_missing),
            'common_feature_tensor_count': len(common_features),
            'baseline_loaded_feature_tensor_count':
                len(baseline_loaded_features),
            'asym_loaded_feature_tensor_count': len(asym_loaded_features),
            'feature_shape_mismatches': feature_shape_mismatches,
            'feature_value_mismatches': feature_value_mismatches,
            'unused_tail_matches_baseline':
                set(asym_result['unused']) ==
                set(baseline_result['unused']),
        },
    }
    if audit_path:
        audit_directory = os.path.dirname(audit_path)
        if audit_directory:
            os.makedirs(audit_directory, exist_ok=True)
        with open(audit_path, 'w', encoding='utf-8') as audit_file:
            json.dump(report, audit_file, indent=2)
        logger.info('saved differential ImageNet audit: %s', audit_path)
    if errors:
        raise RuntimeError(
            'Asym ImageNet differential audit failed: {}'.format(
                '; '.join(errors)))
    logger.info(
        'differential ImageNet audit passed: loaded %d common features.* '
        'tensors; %d baseline-approved unused checkpoint tensors',
        len(asym_loaded_features), len(asym_result['unused']))
    return model, report


def load_multiban_lite_baseline(model, pretrained_path,
                                fusion_logits=(-0.7, 0.7)):
    """Strictly import a single-head baseline into MultiBAN-Lite branch 1.

    Only backbone tensors and the complete baseline ``ban_head`` are copied.
    The level-8 Lite branch remains untouched and optimizer/training metadata
    from the baseline checkpoint is deliberately ignored.
    """
    if not hasattr(model, 'ban_head') or \
            model.ban_head.__class__.__name__ != 'MultiBANLite':
        raise TypeError('baseline import requires a MultiBANLite model')

    checkpoint = torch.load(pretrained_path, map_location='cpu')
    source = checkpoint.get('state_dict', checkpoint)
    source = remove_prefix(source, 'module.')
    target = model.state_dict()

    mapping = {}
    source_backbone = {
        key for key in source if key.startswith('backbone.')}
    target_backbone = {
        key for key in target if key.startswith('backbone.')}
    if source_backbone != target_backbone:
        missing = sorted(target_backbone - source_backbone)
        extra = sorted(source_backbone - target_backbone)
        raise KeyError('backbone key mismatch; missing={}, extra={}'.format(
            missing, extra))
    for key in target_backbone:
        mapping[key] = key

    source_head = {key for key in source if key.startswith('ban_head.')}
    target_f9 = {
        key for key in target if key.startswith('ban_head.branches.1.')}
    mapped_head = {
        'ban_head.branches.1.' + key[len('ban_head.'):]
        for key in source_head}
    if mapped_head != target_f9:
        missing = sorted(target_f9 - mapped_head)
        extra = sorted(mapped_head - target_f9)
        raise KeyError('F9 head key mismatch; missing={}, extra={}'.format(
            missing, extra))
    for source_key in source_head:
        target_key = 'ban_head.branches.1.' + \
            source_key[len('ban_head.'):]
        mapping[target_key] = source_key

    for target_key, source_key in mapping.items():
        if tuple(target[target_key].shape) != tuple(source[source_key].shape):
            raise ValueError(
                'shape mismatch for {} <- {}: {} != {}'.format(
                    target_key, source_key, tuple(target[target_key].shape),
                    tuple(source[source_key].shape)))

    imported = {key: source[source_key] for key, source_key in mapping.items()}
    incompatible = model.load_state_dict(imported, strict=False)
    unexpected = list(incompatible.unexpected_keys)
    if unexpected:
        raise RuntimeError('unexpected imported keys: {}'.format(unexpected))

    logits = torch.as_tensor(
        fusion_logits, dtype=model.ban_head.cls_fusion_logits.dtype,
        device=model.ban_head.cls_fusion_logits.device)
    if logits.shape != model.ban_head.cls_fusion_logits.shape:
        raise ValueError('fusion_logits must have one value per branch')
    with torch.no_grad():
        model.ban_head.cls_fusion_logits.copy_(logits)
        model.ban_head.loc_fusion_logits.copy_(logits)
    logger.info(
        'strictly imported %d backbone and %d F9 head tensors from %s; '
        'F8-Lite and fusion training state were not loaded',
        len(target_backbone), len(target_f9), pretrained_path)
    return model


def capture_rng_state():
    state = {
        'python': random.getstate(),
        'numpy': np.random.get_state(),
        'torch': torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state['cuda'] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state, fallback_seed=0):
    if state is None:
        logger.warning(
            'checkpoint has no RNG state; using deterministic seed %d',
            fallback_seed)
        random.seed(fallback_seed)
        np.random.seed(fallback_seed)
        torch.manual_seed(fallback_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(fallback_seed)
        return False

    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if torch.cuda.is_available():
        if 'cuda' in state:
            # torch.load(..., map_location='cuda') also moves RNG tensors to
            # CUDA, but the CUDA RNG API requires CPU ByteTensor states.
            cuda_states = [cuda_state.cpu()
                           for cuda_state in state['cuda']]
            torch.cuda.set_rng_state_all(cuda_states)
        else:
            logger.warning(
                'checkpoint has no CUDA RNG state; using deterministic '
                'CUDA seed %d', fallback_seed)
            torch.cuda.manual_seed_all(fallback_seed)
    return True


def checkpoint_epoch(ckpt_path):
    checkpoint = torch.load(ckpt_path, map_location='cpu',  weights_only=False)
    return int(checkpoint.get('epoch', 0))


def restore_from(model, optimizer, ckpt_path, scaler=None,
                 lr_scheduler=None, restore_rng=True, fallback_seed=0):
    device = next(model.parameters()).device
    ckpt = torch.load(ckpt_path, map_location=device,  weights_only=False)
    epoch = int(ckpt['epoch'])

    ckpt_model_dict = remove_prefix(ckpt['state_dict'], 'module.')
    check_keys(model, ckpt_model_dict)
    model.load_state_dict(ckpt_model_dict, strict=False)

    check_keys(optimizer, ckpt['optimizer'])
    optimizer.load_state_dict(ckpt['optimizer'])
    if lr_scheduler is not None:
        if 'lr_scheduler' in ckpt:
            lr_scheduler.load_state_dict(ckpt['lr_scheduler'])
        else:
            logger.warning(
                'checkpoint has no LR scheduler state; using the scheduler '
                'initialized deterministically for epoch %d', epoch)
    if scaler is not None:
        if 'scaler' in ckpt:
            scaler.load_state_dict(ckpt['scaler'])
        else:
            logger.warning(
                'checkpoint has no AMP scaler state; using a fresh scaler')
    if restore_rng:
        restore_rng_state(ckpt.get('rng_state'), fallback_seed=fallback_seed)
    return model, optimizer, epoch
