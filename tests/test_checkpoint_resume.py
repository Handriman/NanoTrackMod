import random

import numpy as np
import torch

from nanotrack.utils.model_load import (capture_rng_state, restore_from,
                                        load_pretrain, restore_rng_state)


def _step(model, optimizer, batch):
    optimizer.zero_grad()
    loss = model(batch).square().mean()
    loss.backward()
    optimizer.step()


def test_checkpoint_resume_reproduces_next_step(tmp_path):
    seed = 1234
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    model = torch.nn.Linear(5, 3)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=1, gamma=0.5)
    scaler = torch.amp.GradScaler('cuda', enabled=False)

    _step(model, optimizer, torch.randn(4, 5))
    scheduler.step()
    checkpoint_path = tmp_path / 'resume.pth'
    torch.save({
        'epoch': 1,
        'state_dict': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'lr_scheduler': scheduler.state_dict(),
        'scaler': scaler.state_dict(),
        'rng_state': capture_rng_state(),
    }, checkpoint_path)

    expected_batch = torch.randn(4, 5)
    _step(model, optimizer, expected_batch)
    scheduler.step()
    expected_parameters = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()}
    expected_lr = optimizer.param_groups[0]['lr']
    expected_scaler = scaler.state_dict()

    resumed_model = torch.nn.Linear(5, 3)
    resumed_optimizer = torch.optim.SGD(
        resumed_model.parameters(), lr=0.1, momentum=0.9)
    resumed_scheduler = torch.optim.lr_scheduler.StepLR(
        resumed_optimizer, step_size=1, gamma=0.5)
    resumed_scaler = torch.amp.GradScaler('cuda', enabled=False)
    resumed_model, resumed_optimizer, epoch = restore_from(
        resumed_model, resumed_optimizer, str(checkpoint_path),
        scaler=resumed_scaler, lr_scheduler=resumed_scheduler,
        fallback_seed=seed)

    resumed_batch = torch.randn(4, 5)
    assert epoch == 1
    assert torch.equal(resumed_batch, expected_batch)
    _step(resumed_model, resumed_optimizer, resumed_batch)
    resumed_scheduler.step()

    assert resumed_optimizer.param_groups[0]['lr'] == expected_lr
    assert resumed_scaler.state_dict() == expected_scaler
    for name, parameter in resumed_model.named_parameters():
        assert torch.equal(parameter, expected_parameters[name])


def test_cuda_rng_states_are_moved_to_cpu_before_restore(monkeypatch):
    class FakeCudaState:
        def __init__(self):
            self.cpu_called = False

        def cpu(self):
            self.cpu_called = True
            return torch.zeros(16, dtype=torch.uint8)

    fake_state = FakeCudaState()
    restored = {}
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(
        torch.cuda, 'set_rng_state_all',
        lambda states: restored.setdefault('states', states))
    state = {
        'python': random.getstate(),
        'numpy': np.random.get_state(),
        'torch': torch.get_rng_state(),
        'cuda': [fake_state],
    }

    assert restore_rng_state(state)
    assert fake_state.cpu_called
    assert restored['states'][0].device.type == 'cpu'
    assert restored['states'][0].dtype == torch.uint8


def test_load_pretrain_accepts_trusted_checkpoint_with_numpy_rng_state(
        tmp_path):
    source = torch.nn.Linear(3, 2)
    checkpoint_path = tmp_path / 'training_checkpoint.pth'
    torch.save({
        'state_dict': source.state_dict(),
        'rng_state': capture_rng_state(),
    }, checkpoint_path)

    target = torch.nn.Linear(3, 2)
    load_pretrain(target, str(checkpoint_path))

    for source_parameter, target_parameter in zip(
            source.parameters(), target.parameters()):
        assert torch.equal(source_parameter, target_parameter)
