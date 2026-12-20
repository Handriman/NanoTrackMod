import random

import numpy as np
import torch

from nanotrack.utils.tail_finetune import (
    ConstantTailScheduler, make_data_generator, seed_tail)


def test_constant_tail_scheduler_preserves_group_multipliers():
    parameters = [
        torch.nn.Parameter(torch.ones(1)),
        torch.nn.Parameter(torch.ones(1)),
        torch.nn.Parameter(torch.ones(1)),
    ]
    optimizer = torch.optim.SGD([
        {'params': [parameters[0]], 'lr': 0.005,
         'initial_lr': 0.005},
        {'params': [parameters[1]], 'lr': 0.0005,
         'initial_lr': 0.0005},
        {'params': [parameters[2]], 'lr': 0.00005,
         'initial_lr': 0.00005},
    ], lr=0.005, momentum=0.9)

    scheduler = ConstantTailScheduler(
        optimizer, global_lr=0.0005, base_lr=0.005,
        last_epoch=60)

    assert scheduler.get_cur_lr() == 0.0005
    assert scheduler.get_last_lr() == [0.0005, 0.00005, 0.000005]
    scheduler.step(67)
    assert scheduler.last_epoch == 67
    assert [group['lr'] for group in optimizer.param_groups] == [
        0.0005, 0.00005, 0.000005]
    assert scheduler.state_dict()['type'] == 'constant_tail'


def test_tail_seed_restarts_all_main_rngs():
    seed_tail(654321)
    expected = (
        random.random(),
        np.random.random(),
        torch.rand(1),
    )
    seed_tail(654321)
    actual = (
        random.random(),
        np.random.random(),
        torch.rand(1),
    )
    assert actual[0] == expected[0]
    assert actual[1] == expected[1]
    assert torch.equal(actual[2], expected[2])


def test_data_generators_are_paired_by_seed_and_rank():
    first = make_data_generator(654321, rank=0)
    second = make_data_generator(654321, rank=0)
    other_rank = make_data_generator(654321, rank=1)

    first_values = torch.rand(8, generator=first)
    assert torch.equal(first_values, torch.rand(8, generator=second))
    assert not torch.equal(first_values, torch.rand(8, generator=other_rank))
