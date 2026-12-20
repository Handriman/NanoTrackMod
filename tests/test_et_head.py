import torch
import torch.nn.functional as F

from nanotrack.models.head.ban_v3 import (
    DepthwiseBAN,
    DepthwiseBANET,
    ExportableExemplarBlock,
)


def _dynamic_reference(block, x):
    attention = block.attention_weights(x)
    depthwise_outputs = []
    for expert in range(block.num_experts):
        start = expert * block.channels
        end = start + block.channels
        depthwise_outputs.append(F.conv2d(
            x, block.depthwise_bank.weight[start:end], padding=1,
            groups=block.channels))
    depthwise = torch.stack(depthwise_outputs, dim=1)
    depthwise = (depthwise * attention[:, :, None, None, None]).sum(1)
    depthwise = block.depthwise_relu(block.depthwise_bn(depthwise))

    pointwise_outputs = []
    for expert in range(block.num_experts):
        start = expert * block.channels
        end = start + block.channels
        pointwise_outputs.append(F.conv2d(
            depthwise, block.pointwise_bank.weight[start:end]))
    pointwise = torch.stack(pointwise_outputs, dim=1)
    pointwise = (pointwise * attention[:, :, None, None, None]).sum(1)
    pointwise = block.pointwise_relu(block.pointwise_bn(pointwise))
    residual = block.norm1(x + pointwise)
    return block.norm2(residual + block.ffn(residual))


def test_static_expert_banks_match_dynamic_reference_for_batch():
    torch.manual_seed(7)
    block = ExportableExemplarBlock(dropout=0.1).eval()
    x = torch.randn(3, 48, 9, 7)
    with torch.no_grad():
        actual = block(x)
        expected = _dynamic_reference(block, x)
    assert (actual - expected).abs().max().item() < 1e-5


def test_et_head_forward_backward_attention_and_independence():
    torch.manual_seed(11)
    head = DepthwiseBANET().train()
    z = torch.randn(2, 96, 8, 8)
    x = torch.randn(2, 96, 16, 16)
    cls, loc = head(z, x)

    assert cls.shape == (2, 2, 15, 15)
    assert loc.shape == (2, 4, 15, 15)
    assert torch.isfinite(cls).all()
    assert torch.isfinite(loc).all()
    assert (loc > 0).all()

    (cls.square().mean() + loc.log().square().mean()).backward()
    required_names = (
        'projection', '.query.', '.keys', 'depthwise_bank',
        'pointwise_bank', 'depthwise_bn', 'pointwise_bn', '.norm', '.ffn.',
    )
    for required_name in required_names:
        matching = [
            (name, parameter) for name, parameter in head.named_parameters()
            if required_name in name]
        assert matching, required_name
        assert all(parameter.grad is not None for _, parameter in matching), \
            required_name
        assert any(parameter.grad.abs().sum() > 0
                   for _, parameter in matching), required_name

    all_blocks = list(head.cls_blocks) + list(head.reg_blocks)
    parameter_ids = [
        {id(parameter) for parameter in block.parameters()}
        for block in all_blocks]
    for index, ids in enumerate(parameter_ids):
        for other_ids in parameter_ids[index + 1:]:
            assert ids.isdisjoint(other_ids)

    for block in all_blocks:
        attention = block._last_attention
        assert attention is not None
        assert torch.isfinite(attention).all()
        assert torch.allclose(
            attention.sum(dim=1), torch.ones(attention.size(0)), atol=1e-6)
        assert torch.allclose(
            attention.mean(dim=0), torch.full((4,), 0.25), atol=0.03)

    probe = ExportableExemplarBlock().eval()
    with torch.no_grad():
        diverse = probe.attention_weights(torch.randn(64, 48, 7, 7))
        first = diverse[:2]
        second = probe.attention_weights(torch.randn(2, 48, 7, 7) + 2.0)
    assert not torch.equal(first, second)
    assert diverse.argmax(dim=1).unique().numel() > 1


def test_et_head_overfits_cached_features_without_nonfinite_values():
    torch.manual_seed(44)
    head = DepthwiseBANET().eval()
    optimizer = torch.optim.Adam(head.parameters(), lr=5e-4)
    z = torch.randn(2, 96, 8, 8)
    x = torch.randn(2, 96, 16, 16)
    cls_target = torch.randn(2, 2, 15, 15) * 0.1
    loc_log_target = torch.randn(2, 4, 15, 15) * 0.1
    losses = []
    cls_losses = []
    loc_losses = []
    for _ in range(12):
        optimizer.zero_grad()
        cls, loc = head(z, x)
        cls_loss = (cls - cls_target).square().mean()
        loc_loss = (loc.log() - loc_log_target).square().mean()
        loss = cls_loss + loc_loss
        assert torch.isfinite(loss)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        cls_losses.append(cls_loss.item())
        loc_losses.append(loc_loss.item())

    assert losses[-1] < losses[0]
    assert cls_losses[-1] < cls_losses[0]
    assert loc_losses[-1] < loc_losses[0]
    for blocks in (head.cls_blocks, head.reg_blocks):
        for block in blocks:
            for bank in (block.depthwise_bank, block.pointwise_bank):
                gradients = bank.weight.grad.reshape(4, -1).abs().sum(dim=1)
                assert (gradients > 0).all()


def test_et_parameter_budget_matches_design():
    baseline = sum(parameter.numel()
                   for parameter in DepthwiseBAN().parameters())
    et_head = sum(parameter.numel()
                  for parameter in DepthwiseBANET().parameters())
    assert baseline == 259078
    assert et_head == 276838
    assert et_head - baseline == 17760


def test_et_head_cuda_amp_if_available():
    if not torch.cuda.is_available():
        return
    head = DepthwiseBANET().cuda().train()
    z = torch.randn(2, 96, 8, 8, device='cuda')
    x = torch.randn(2, 96, 16, 16, device='cuda')
    with torch.amp.autocast('cuda'):
        cls, loc = head(z, x)
        loss = cls.float().square().mean() + loc.float().log().square().mean()
    loss.backward()
    assert torch.isfinite(loc).all() and (loc > 0).all()
    assert head.cls_blocks[0].keys.grad is not None
