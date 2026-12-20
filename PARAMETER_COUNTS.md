# NanoTrackV3 Parameter Counts

## Summary

This file logs parameter counts for the baseline NanoTrackV3 head, the SE-head
experiment, and the Coordinate Attention head experiment.

Both models use the same backbone and neck:

- backbone: `mobilenetv3_small_v3`
- neck: `AdjustLayer`
- adjusted feature channels: `96`

The only intended architectural difference is the BAN head:

- baseline: `DepthwiseBAN`
- SE experiment: `DepthwiseBANSE`
- Coordinate Attention experiment: `DepthwiseBANCoordAtt`

## Results

| Model config | Head type | Total params | Trainable params |
| --- | --- | ---: | ---: |
| `models/config/configv3_got10k_local.yaml` | `DepthwiseBAN` | 550,854 | 550,854 |
| `models/config/configv3_got10k_local_head_se.yaml` | `DepthwiseBANSE` | 560,310 | 560,310 |
| `models/config/configv3_got10k_local_head_coordatt.yaml` | `DepthwiseBANCoordAtt` | 565,206 | 565,206 |

## Module Breakdown

| Module | `DepthwiseBAN` params | `DepthwiseBANSE` params | `DepthwiseBANCoordAtt` params |
| --- | ---: | ---: | ---: |
| Backbone | 282,368 | 282,368 | 282,368 |
| Neck | 9,408 | 9,408 | 9,408 |
| BAN head | 259,078 | 268,534 | 273,430 |
| Full model | 550,854 | 560,310 | 565,206 |

## SE Parameter Delta

The new `DepthwiseBANSE` adds two SE blocks:

- `se_cls`
- `se_reg`

Each SE block uses:

```text
Conv2d(96 -> 24, 1x1): 96 * 24 + 24 = 2,328 params
Conv2d(24 -> 96, 1x1): 24 * 96 + 96 = 2,400 params
```

So one SE block adds:

```text
2,328 + 2,400 = 4,728 params
```

Two SE blocks add:

```text
4,728 * 2 = 9,456 params
```

This exactly matches the measured model delta:

```text
560,310 - 550,854 = 9,456
```

## Coordinate Attention Parameter Delta

The new `DepthwiseBANCoordAtt` adds two Coordinate Attention blocks:

- `coord_cls`
- `coord_reg`

Each Coordinate Attention block uses:

```text
Conv2d(96 -> 24, 1x1): 96 * 24 + 24 = 2,328 params
BatchNorm2d(24): 24 + 24 = 48 params
Conv2d(24 -> 96, 1x1) for height attention: 24 * 96 + 96 = 2,400 params
Conv2d(24 -> 96, 1x1) for width attention: 24 * 96 + 96 = 2,400 params
```

So one Coordinate Attention block adds:

```text
2,328 + 48 + 2,400 + 2,400 = 7,176 params
```

Two Coordinate Attention blocks add:

```text
7,176 * 2 = 14,352 params
```

This exactly matches the measured model delta:

```text
565,206 - 550,854 = 14,352
```

## Counting Method

Counts were measured by instantiating `ModelBuilder` with each config and
summing PyTorch parameter tensors:

```python
total = sum(p.numel() for p in module.parameters())
trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
```

Commands were run separately per config so the repository's global `cfg` object
did not retain state between model builds.

## Notes

The SE modification increases the full model size by about:

```text
9,456 / 550,854 = 1.72%
```

The Coordinate Attention modification increases the full model size by about:

```text
14,352 / 550,854 = 2.61%
```

The backbone and neck are unchanged. Existing configs using `DepthwiseBAN` still
instantiate the old model and keep the old parameter count.
