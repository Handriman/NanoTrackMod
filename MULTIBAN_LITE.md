# MultiBAN-Lite

MultiBAN-Lite fuses a narrow level-8 branch with the unchanged level-9
`DepthwiseBAN(96, 96)`. The public head output remains fused `(cls, loc)`.
Per-branch tensors are exposed by `forward_branches()` and `diagnostics()`;
there are no auxiliary branch losses. Classification logits are fused before
`log_softmax`, while already-positive ltrb distances are fused linearly after
each branch applies `exp(clamp(x, -10, 10))`.

The working configuration is
`models/config/configv3_multiban_lite_D1.yaml`. `learned` is the training and
primary evaluation mode. `equal`, `branch0`, and `branch1` are diagnostics,
not alternative production configurations.

## Initialization

The primary experiment does not import the trained baseline head. The
MobileNetV3 backbone is initialized from
`models/pretrained/mobilenetv3_small_1.0.pth`, exactly as in MultiBAN-2, while
both F8-Lite and F9 heads are initialized randomly. This removes the initial
advantage that caused an imported F9 to suppress the new F8 branch.

Classification and localization fusion start at fixed weights `[0.3, 0.7]`,
represented by centered logits `[-0.42364893, 0.42364893]`. No minimum branch
weight, entropy loss, or other anti-collapse constraint is used.

The strict e59 importer remains available for reproducibility of the abandoned
adaptation experiment, but `TRAIN.BASELINE_PRETRAINED` is empty in the working
config. The audited source has AO `0.6792104939`, contains `epoch=59`, was
saved before epoch 60 completed, and has no `checkpoint_e60.pth`.

## Training

```bash
python bin/train.py \
  --cfg models/config/configv3_multiban_lite_D1.yaml \
  --seed 123456
```

The optimizer is created once with fixed named groups `backbone`, `f9`,
`f8_lite`, and `fusion`. During epochs 0-9 the backbone is frozen, both random
heads train jointly at 1x LR, and fusion remains fixed at `[0.3, 0.7]`. During
epochs 10-59 the backbone trains at 0.1x, both heads remain at 1x, and fusion
is unfrozen at 0.05x. The standard global LR schedule spans all 60 epochs.
Frozen backbone BatchNorm layers remain in eval mode.

## Evaluation and diagnostics

Primary evaluation uses the unchanged tracker path and fixed parameters
`penalty_k=0.13`, `window_influence=0.45`, and `LR=0.45` from the config:

```bash
python bin/test.py \
  --dataset GOT-10k \
  --dataset_root my_got10k \
  --config models/config/configv3_multiban_lite_D1.yaml \
  --snapshot models/snapshot/multiban_lite_joint_D1/checkpoint_e60.pth \
  --tracker_name multiban_lite_learned \
  --multiban-mode learned
```

Repeat with `--multiban-mode branch0`, `branch1`, and `equal` under distinct
tracker names for diagnostic reports. Baseline-equivalence acceptance requires
F9 tensor equality on identical head inputs, one-video branch1 trajectory
agreement within `1e-5`, and branch1-only GOT-10k AO agreement within `1e-4`
under identical runtime and tracker parameters.

## Smoke checks, profiling, and export

```bash
python -m py_compile \
  nanotrack/models/head/ban_v3.py \
  nanotrack/utils/model_load.py \
  nanotrack/utils/multiban_lite.py \
  bin/train.py
pytest -q tests/test_multiban_lite.py tests/test_checkpoint_resume.py

python tools/profile_tracker.py \
  --config models/config/configv3_multiban_lite_D1.yaml \
  --snapshot models/snapshot/multiban_lite_joint_D1/checkpoint_e60.pth \
  --report reports/multiban_lite_joint_D1/profile.json

python pytorch2onnx.py \
  --config models/config/configv3_multiban_lite_D1.yaml \
  --snapshot models/snapshot/multiban_lite_joint_D1/checkpoint_e60.pth \
  --output-dir models/onnx/multiban_lite_joint_D1 \
  --verify
```

Profile reports should be compared against both the baseline and MultiBAN-2
for parameters, FLOPs, latency/FPS, and peak VRAM.

## Local implementation verification

The implementation-time CPU check used PyTorch with one thread and 10 timed
iterations (3 warmups). These latency numbers are only a smoke comparison, not
a deployment benchmark:

| Model | Parameters | FLOPs / track | CPU latency | CPU FPS |
|---|---:|---:|---:|---:|
| Baseline e59 | 550,854 | 219,171,200 | 5.425 ms | 184.3 |
| MultiBAN-2 e59 | 805,328 | 323,529,426 | 8.036 ms | 124.4 |
| MultiBAN-Lite | 609,872 | 242,343,186 | 6.339 ms | 157.8 |

MultiBAN-Lite is 1.107x the baseline parameter count and 1.106x its FLOPs; it
uses about 75.7% of MultiBAN-2's parameters and 74.9% of its FLOPs. GPU VRAM
was not measured because CUDA was unavailable. The earlier imported-F9 loader
was separately verified to reproduce baseline raw outputs and a 100-frame
trajectory exactly (`max_abs=0.0`); that result validates the loader but is not
an expected property of the current random-head experiment. Full GOT-10k AO
validation remains work for the trained checkpoint.

ONNX Runtime and OpenCV DNN verification both passed for the branch1
diagnostic export (raw cls/loc max error below `1e-4`). A randomly initialized
learned F8 branch can produce large positive ltrb values and failed the strict
absolute loc threshold; learned-mode export must therefore be repeated with
the trained MultiBAN-Lite checkpoint.
