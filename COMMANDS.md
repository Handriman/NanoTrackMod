# NanoTrack Command Reference

This file collects the practical commands for the current local NanoTrack setup.
Run commands from the repository root:

```bash
cd /home/handri/Programming/Python/SiamTrackers/NanoTrack
```

## Environment Checks

Check Python, PyTorch, and CUDA visibility:

```bash
python --version
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.device_count())"
```

Check that the compiled GOT/VOT region extension imports:

```bash
python -c "import toolkit.utils.region as r; print(r.__file__)"
```

## Build Native Extension

Rebuild the Cython/C extension after changing `toolkit/utils/region.pyx` or after switching Python environments:

```bash
python setup.py build_ext --inplace
```

Expected output includes a compiled file similar to:

```text
toolkit/utils/region.cpython-312-x86_64-linux-gnu.so
```

## Prepare GOT-10k For Training

Raw dataset root used here:

```text
my_got10k/
  train/
  val/
  test/
```

NanoTrack training uses centered SiamFC-style crops from:

```text
prepared_data/GOT-10k/crop511/
prepared_data/GOT-10k/train.json
```

Prepare a small training subset for a quick smoke test:

```bash
python tools/prepare_got10k_nanotrack.py \
  --src my_got10k \
  --dst prepared_data/GOT-10k \
  --subset train \
  --max-videos 20 \
  --num-workers 4 \
  --overwrite
```

Prepare the full training split:

```bash
python tools/prepare_got10k_nanotrack.py \
  --src my_got10k \
  --dst prepared_data/GOT-10k \
  --subset train \
  --num-workers 8 \
  --overwrite
```

Important: checkpoints trained before the crop-coordinate fix should be treated as invalid for quality comparison.

## Inspect Dataset And Ground Truth

Visualize raw GOT-10k boxes on original frames:

```bash
python tools/visualize_got10k_groundtruth.py \
  --dataset_root my_got10k \
  --subset train \
  --video GOT-10k_Train_000001 \
  --sample_dir visualizations/gt_samples_GOT-10k_Train_000001 \
  --sample_every 20
```

Visualize the prepared `crop511` training samples and the bbox used by NanoTrack:

```bash
python tools/visualize_nanotrack_prepared.py \
  --prepared_root prepared_data/GOT-10k \
  --video GOT-10k_Train_000001 \
  --sample_dir visualizations/prepared_samples_GOT-10k_Train_000001 \
  --sample_every 20
```

Run a loader smoke test:

```bash
python - <<'PY'
from nanotrack.core.config import cfg
cfg.merge_from_file('./models/config/configv3_got10k_local.yaml')
from nanotrack.datasets.dataset import BANDataset
d = BANDataset()
s = d[0]
print(len(d), s['template'].shape, s['search'].shape, s['label_cls'].shape, s['label_loc'].shape)
PY
```

## Train

Local training config:

```text
models/config/configv3_got10k_local.yaml
```

Start training:

```bash
python bin/train.py --cfg ./models/config/configv3_got10k_local.yaml
```

Training writes checkpoints to:

```text
models/snapshot/checkpoint_e*.pth
```

If CUDA is available to PyTorch and enabled in the config, training runs on GPU. Otherwise the patched code falls back to CPU and logs the selected device.

## Test A Checkpoint

Run one validation video and save raw tracking results without benchmark evaluation:

```bash
python bin/test.py \
  --dataset GOT-10k \
  --dataset_root my_got10k \
  --config ./models/config/configv3_got10k_local.yaml \
  --snapshot ./models/snapshot/checkpoint_e49.pth \
  --tracker_name nanotrack_local_e49 \
  --video GOT-10k_Val_000001 \
  --skip_eval \
  --num 1
```

Run the full GOT-10k validation split and evaluation:

```bash
python bin/test.py \
  --dataset GOT-10k \
  --dataset_root my_got10k \
  --config ./models/config/configv3_got10k_local.yaml \
  --snapshot ./models/snapshot/checkpoint_e49.pth \
  --tracker_name nanotrack_local_e49 \
  --num 1
```

Results are written under:

```text
results/GOT-10k/<tracker_name>/
reports/GOT-10k/<tracker_name>/
```

## Test Pretrained ONNX With OpenCV

Run the pretrained NanoTrackV3 ONNX model through OpenCV-DNN on GOT-10k val:

```bash
env MPLCONFIGDIR=/tmp/matplotlib python bin/test_onnx_opencv.py \
  --dataset GOT-10k \
  --dataset_root my_got10k \
  --config ./models/config/configv3.yaml \
  --backbone ./models/nanotrackv3/nanotrack_backbone.onnx \
  --head ./models/nanotrackv3/nanotrack_head.onnx \
  --tracker_name nanotrackv3_onnx_opencv \
  --num 1
```

Smoke-test one video without evaluation:

```bash
env MPLCONFIGDIR=/tmp/matplotlib python bin/test_onnx_opencv.py \
  --dataset GOT-10k \
  --dataset_root my_got10k \
  --config ./models/config/configv3.yaml \
  --backbone ./models/nanotrackv3/nanotrack_backbone.onnx \
  --head ./models/nanotrackv3/nanotrack_head.onnx \
  --tracker_name nanotrackv3_onnx_opencv_smoke \
  --video GOT-10k_Val_000001 \
  --skip_eval \
  --num 1
```

Latest NanoTrackV3 ONNX baseline on the local GOT-10k val split:

```text
ao=0.719713766299
sr=0.851207078965
speed_fps=175.460292465128
```

## Evaluate Existing Results

Run evaluation again without re-tracking:

```bash
python bin/eval.py \
  --dataset GOT-10k \
  --dataset_root my_got10k \
  --tracker_path ./results \
  --tracker_name nanotrack_local_e49 \
  --num 1
```

## Visualize Predictions

Render prediction vs ground truth for a validation video:

```bash
python tools/visualize_got10k_result.py \
  --dataset_root my_got10k \
  --tracker_name nanotrack_local_e49 \
  --video GOT-10k_Val_000001
```

Default output:

```text
visualizations/nanotrack_local_e49_GOT-10k_Val_000001.mp4
```

## Demo Video

Run the original demo with a pretrained model:

```bash
python bin/demo.py \
  --config ./models/config/configv3.yaml \
  --snapshot models/pretrained/nanotrackv3.pth \
  --video_name ./bin/girl_dance.mp4 \
  --save
```

Note: `bin/demo.py` still follows the original CUDA-oriented path. Use it when CUDA is visible, or patch it like `bin/test.py` if CPU fallback is needed.

## Speed, MACs, And Export

Measure tracking speed for a checkpoint:

```bash
python cal_speed.py \
  --config ./models/config/configv3_got10k_local.yaml \
  --snapshot ./models/snapshot/checkpoint_e49.pth
```

Calculate MACs and parameter count:

```bash
python cal_macs_params.py
```

Export PyTorch weights to ONNX:

```bash
mkdir -p models/onnx
python pytorch2onnx.py \
  --config ./models/config/configv3_got10k_local.yaml \
  --snapshot ./models/snapshot/checkpoint_e49.pth
```

Outputs:

```text
models/onnx/nanotrack_backbone.onnx
models/onnx/nanotrack_head.onnx
```

## Useful Repository Checks

Show changed source files and local artifacts:

```bash
git status --short
```

Show a compact diff summary:

```bash
git diff --stat
```

Common generated/local artifact paths that should not be committed:

```text
logs/
models/snapshot/checkpoint_e*.pth
my_got10k/
prepared_data/
reports/
results/
toolkit/utils/*.so
visualizations/
__pycache__/
```
