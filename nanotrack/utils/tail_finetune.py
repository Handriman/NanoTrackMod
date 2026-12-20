"""Utilities for a reproducible constant-LR fine-tuning tail."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


class ConstantTailScheduler:
    """Keep one global LR while preserving optimizer-group multipliers."""

    def __init__(self, optimizer, global_lr, base_lr, last_epoch):
        if global_lr <= 0 or base_lr <= 0:
            raise ValueError('global_lr and base_lr must be positive')
        self.optimizer = optimizer
        self.global_lr = float(global_lr)
        self.base_lr = float(base_lr)
        self.last_epoch = int(last_epoch)
        self.group_multipliers = []
        for group in optimizer.param_groups:
            initial_lr = float(group.get('initial_lr', self.base_lr))
            self.group_multipliers.append(initial_lr / self.base_lr)
        self._last_lr = []
        self.step(self.last_epoch)

    def step(self, epoch=None):
        if epoch is not None:
            self.last_epoch = int(epoch)
        else:
            self.last_epoch += 1
        self._last_lr = []
        for group, multiplier in zip(
                self.optimizer.param_groups, self.group_multipliers):
            lr = self.global_lr * multiplier
            group['lr'] = lr
            group['tail_lr_multiplier'] = multiplier
            self._last_lr.append(lr)

    def get_cur_lr(self):
        return self.global_lr

    def get_last_lr(self):
        return list(self._last_lr)

    def state_dict(self):
        return {
            'type': 'constant_tail',
            'global_lr': self.global_lr,
            'base_lr': self.base_lr,
            'last_epoch': self.last_epoch,
            'group_multipliers': list(self.group_multipliers),
            '_last_lr': list(self._last_lr),
        }

    def __repr__(self):
        return (
            '(ConstantTailScheduler global_lr={} last_epoch={} '
            'group_multipliers={})'
        ).format(
            self.global_lr, self.last_epoch, self.group_multipliers)


def seed_tail(seed):
    """Reset all main-process RNGs after checkpoint restoration."""
    seed = int(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def seed_data_worker(_worker_id):
    """Give every DataLoader worker deterministic Python/NumPy RNGs."""
    worker_seed = torch.initial_seed() % (2 ** 32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def make_data_generator(seed, rank=0):
    generator = torch.Generator()
    generator.manual_seed(int(seed) + int(rank))
    return generator
