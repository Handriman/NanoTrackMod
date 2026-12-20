# NanoTrackV3 SE Head Report

## Summary

Added an experimental NanoTrackV3 head variant named `DepthwiseBANSE`.
It keeps the existing MobileNetV3 backbone, neck, tracker, dataset pipeline,
losses, and training loop unchanged, while adding lightweight squeeze-and-
excitation channel attention after the BAN feature fusion layers.

The baseline `DepthwiseBAN` head is still registered and still works with the
old configs. The new behavior is enabled only when a config sets:

```yaml
BAN:
    TYPE: DepthwiseBANSE
```

## Code Changes

### `nanotrack/models/head/ban_v3.py`

Added a new `SEBlock` module:

```text
AdaptiveAvgPool2d(1)
Conv2d(channels -> channels // 4, 1x1)
ReLU
Conv2d(channels // 4 -> channels, 1x1)
Sigmoid
channel-wise multiplication
```

For the current NanoTrackV3 channel width, this means:

```text
96 -> 24 -> 96
```

The block computes one attention value per channel and multiplies the original
feature map by that channel attention tensor. This gives the head a small amount
of channel recalibration capacity without changing spatial resolution or the
output tensor shapes.

Added a new head class:

```python
class DepthwiseBANSE(DepthwiseBAN):
```

`DepthwiseBANSE` inherits the existing `DepthwiseBAN` construction, including:

- depthwise correlation branches
- pixelwise correlation branches
- `down_cls`
- `down_reg`
- classification tower
- bbox regression tower
- final `cls_logits`
- final `bbox_pred`

The only architectural difference is that two SE blocks are inserted after the
fusion/reduction layers:

```text
x_pw_reg + x_dw_reg -> concat -> down_reg -> se_reg -> bbox_tower -> bbox_pred
x_pw_cls + x_dw_cls -> concat -> down_cls -> se_cls -> cls_tower -> cls_logits
```

So the feature flow changes from:

```text
down_reg -> bbox_tower
down_cls -> cls_tower
```

to:

```text
down_reg -> SE -> bbox_tower
down_cls -> SE -> cls_tower
```

The head outputs remain unchanged:

```text
cls: [batch, 2, 15, 15]
loc: [batch, 4, 15, 15]
```

This means the existing loss code, tracker code, and evaluation code do not need
to change.

### `nanotrack/models/head/__init__.py`

Registered the new head in the BAN head factory:

```python
from nanotrack.models.head.ban_v3 import UPChannelBAN, DepthwiseBAN, DepthwiseBANSE
```

and:

```python
BANS = {
        'UPChannelBAN': UPChannelBAN,
        'DepthwiseBAN': DepthwiseBAN,
        'DepthwiseBANSE': DepthwiseBANSE
       }
```

This makes the new head selectable from YAML configs through `BAN.TYPE`.

## Config Changes

Added a separate experiment config:

```text
models/config/configv3_got10k_local_head_se.yaml
```

The important difference is:

```yaml
BAN:
    BAN: True
    TYPE: DepthwiseBANSE
    KWARGS:
        in_channels:  96
        out_channels: 96
```

The backbone and neck channel settings stay the same:

```yaml
BACKBONE:
    TYPE: "mobilenetv3_small_v3"

ADJUST:
    KWARGS:
        in_channels:  96
        out_channels: 96
```

This matters because `DepthwiseBANSE` expects the same 96-channel adjusted
feature maps as the original `DepthwiseBAN`.

The config also uses its own snapshot directory:

```yaml
TRAIN:
    SNAPSHOT_DIR: './models/snapshot/head_se_v1'
```

This avoids mixing baseline checkpoints and SE-head checkpoints.

## How This Affects Existing Configs

Existing configs that use:

```yaml
BAN:
    TYPE: DepthwiseBAN
```

continue to use the original head.

To switch an existing config, such as `configv3_base.yaml`, to the SE-head,
change only:

```yaml
BAN:
    TYPE: DepthwiseBAN
```

to:

```yaml
BAN:
    TYPE: DepthwiseBANSE
```

Recommended additional change:

```yaml
TRAIN:
    SNAPSHOT_DIR: './models/snapshot/head_se_v1'
```

For GOT-only local training, do not keep the multi-dataset style
`VIDEOS_PER_EPOCH: 400000`. Use a smaller GOT-only value such as:

```yaml
DATASET:
    NAMES:
    - 'GOT'

    VIDEOS_PER_EPOCH: 8000
```

`VIDEOS_PER_EPOCH: 400000` is more appropriate for the original mixed dataset
setup with GOT, VID, YouTubeBB, COCO, DET, and LaSOT. For GOT-only training it
makes each epoch much longer and repeatedly samples the same dataset.

## Compatibility Notes

The old `DepthwiseBAN` architecture remains available and unchanged from the
config user's point of view.

Old checkpoints are not fully head-compatible with `DepthwiseBANSE`, because the
new head has extra parameters:

```text
se_reg
se_cls
```

Backbone weights remain compatible, but loading an old full-model checkpoint into
the SE-head model can produce missing-key warnings for the new SE parameters.

For a clean SE experiment, train with the SE config and save to a separate
snapshot directory.

## Verification

Syntax check passed:

```bash
python -m py_compile nanotrack/models/head/ban_v3.py nanotrack/models/head/__init__.py bin/train.py
```

Random forward smoke passed:

```text
head: DepthwiseBANSE
cls_shape: (2, 2, 15, 15)
loc_shape: (2, 4, 15, 15)
cls_finite: True
loc_finite: True
loc_positive: True
```

Local GOT dataset smoke passed:

```text
dataset_len: 600
batch_template: (2, 3, 127, 127)
batch_search: (2, 3, 255, 255)
total_loss: finite
cls_loss: finite
loc_loss: finite
```
