# NanoTrack

PyTorch single-object tracking with local GOT-10k training, architecture
experiments, ONNX export, and evaluation tools. The original project description
and published metrics are preserved below; they are not measurements of the
local experimental variants.

## Quick start

Run commands from this directory. Python 3.12 and PyTorch 2.7 are used in the
current local environment. Install a PyTorch build matching your CPU/CUDA setup,
then install the remaining dependencies in an isolated environment:

```bash
python -m venv .venv
source .venv/bin/activate
# Install the appropriate PyTorch build here if the default is unsuitable.
python -m pip install -r requirements-dev.txt
python setup.py build_ext --inplace
python -m pytest -q
```

The native extension needs a C compiler. `requirements.txt` contains training,
demo, and evaluation dependencies; `requirements-dev.txt` adds pytest;
`requirements-onnx.txt` adds ONNX export and CPU ONNX Runtime. GPU ONNX Runtime,
TensorRT, and CUDA-enabled OpenCV require a platform-specific installation.
Use one OpenCV distribution per environment: a GUI build is required for the
demo, while some paper experiments require the contrib trackers. Preserve an
existing custom OpenCV build when setting up dependencies.

Weights and datasets are separate local inputs and are not installed by these
commands. Keep each checkpoint paired with the config used to train it.

## Repository map

| Path | Purpose |
| --- | --- |
| `nanotrack/` | Models, datasets, losses, tracking, and configuration |
| `bin/` | Training, tracking, evaluation, and interactive demo |
| `models/config/` | Model and experiment YAML configs |
| `tools/` | Dataset preparation, diagnostics, and experiment runners |
| `tools/paper/` | Reproducible export, benchmark, and paper workflows |
| `toolkit/`, `got10k/` | Dataset adapters and evaluation helpers |
| `tests/` | Automated regression tests |
| `minimal_tracking/` | Standalone inference example with its own README |

Datasets, crops, snapshots, logs, reports, videos, and generated exports are local
artifacts. They should stay outside commits. Ignore rules for root dataset
folders deliberately do not hide Python dataset packages inside the source tree.

## Common workflows

Demo with a local V3 checkpoint and video (omit `--video_name` for the webcam):

```bash
python bin/demo.py --config models/config/configv3.yaml \
  --snapshot models/pretrained/nanotrackv3.pth --video_name /path/to/video.mp4
```

Select the initial object with the mouse and confirm with Enter/Space. Cancel
selection with C; exit tracking with Q or Escape. `--bbox X Y W H` supplies the
initial box directly, and `--save` writes a sibling `*_tracking.mp4` file. The
demo uses CPU when CUDA is unavailable or disabled in the config.

Prepare GOT-10k crops, then train with the matching local config:

```bash
python tools/prepare_got10k_nanotrack.py --src my_got10k \
  --dst prepared_data/GOT-10k --subset train --num-workers 4
python bin/train.py --cfg models/config/configv3_got10k_local.yaml
```

The training config defines dataset paths, pretrained backbone, and checkpoint
output directory. Check those paths before launching a long run. For a short
tracking check, use a config/checkpoint pair from your own run:

```bash
python bin/test.py --dataset GOT-10k --dataset_root my_got10k \
  --config models/config/configv3_got10k_local.yaml \
  --snapshot /path/to/checkpoint.pth --tracker_name smoke \
  --video GOT-10k_Val_000001 --skip_eval
```

`python -m pytest -q` collects only `tests/`, avoiding dataset traversal and CLI
scripts named `test_*.py`. Tests needing CUDA or optional packages may skip. The
historical baseline checkpoint audit is opt-in and loads a trusted local
training checkpoint, including its saved RNG state:

```bash
python -m pytest -q -m local_checkpoint
```

For syntax checks, use `python -m py_compile path/to/edited_file.py`. Full
training and benchmark validation additionally require local datasets and weights.

## Further documentation

- [Commands and local dataset setup](COMMANDS.md)
- [Local implementation changes](CHANGES_LOCAL.md)
- [Paper and Jetson workflows](tools/paper/README.md)
- [Tracking quality by size, motion, visibility, and time](tools/TRACKING_QUALITY.md)
- [MultiBAN-2](MULTIBAN2.md), [MultiBAN-Lite](MULTIBAN_LITE.md)
- [Asymmetric backbone](ASYM_NANOTRACK.md)
- [Tail fine-tuning](TAIL_FINETUNING.md)
- [Standalone tracking example](minimal_tracking/README.md)

## Original project reference

The following is the upstream documentation. Its model-selection instructions,
platform paths, and example commands describe the original implementation; use
the local workflows above for this checkout.

### Original NanoTrack overview
【2023.02.25】Update NanoTrackV3

<center>NanoTrackV1 Architecture</center>

![network](../image/nanotrack_network.png)

- NanoTrack is a lightweight and high speed tracking network which mainly referring to SiamBAN and LightTrack. It is suitable for deployment on embedded or mobile devices. In fact, V1 and V2 can run at **> 200FPS** on Apple M1 CPU.

| Trackers|  Backbone Size(*.onnx)  |Head Size (*.onnx) | FLOPs| Parameters  |  
| :------------: |:------------: | :------------: | :------------: | :------------: |
| NanoTrackV1  | 752K  | 384K  | 75.6M  | 287.9K  |  
|  NanoTrackV2 | 1.0M  | 712K  |84.6M   |334.1K   |
| NanoTrackV3  | 1.4M| 1.1M|115.6M  | 541.4K  | 

- Experiments show that NanoTrack has good performance on tracking datasets.

| Trackers            |   Backbone   | Model Size(*.pth) | VOT2018 EAO | VOT2019 EAO | GOT-10k-Val AO | GOT-10k-Val SR | DTB70 Success | DTB70 Precision |
| :------------------ | :----------: | :------: | :---------: | :---------: | :------------: | :------------: | :-----------: | :-------------: |
| NanoTrackV1         | MobileNetV3  |  2.4MB   |    0.311    |    0.247    |     0.604      |     0.724      |     0.532     |      0.727      |
| NanoTrackV2         | MobileNetV3  |  2.0MB   |    0.352    |    0.270    |     0.680      |     0.817      |     0.584     |      0.753      |
| NanoTrackV3         | MobileNetV3  |  3.4MB   |    0.449    |    0.296    |     0.719      |     0.848      |     0.628     |      0.815      |
| CVPR2021 LightTrack | MobileNetV3  |  7.7MB   |    0.418    |    0.328    |      0.75      |     0.877      |     0.591     |      0.766      |
| WACV2022 SiamTPN    | ShuffleNetV2 |  62.2MB  |    0.191    |    0.209    |     0.728      |     0.865      |     0.572     |      0.728      |
| ICRA2021 SiamAPN    |   AlexNet    | 118.7MB  |    0.248    |    0.235    |     0.622      |     0.708      |     0.585     |      0.786      |
| IROS2021 SiamAPN++  |   AlexNet    |  187MB   |    0.268    |    0.234    |     0.635      |      0.73      |     0.594     |      0.791      |
- For NanoTrackV1, we provide [Android demo](https://github.com/HonglinChu/NanoTrack/tree/master/ncnn_android_nanotrack) and [MacOS demo](https://github.com/HonglinChu/NanoTrack/tree/master/ncnn_macos_nanotrack) based on ncnn inference framework. 

- We also provide [PyTorch code](https://github.com/HonglinChu/SiamTrackers/tree/master/NanoTrack). It is friendly for training with much lower GPU memory cost than other models. NanoTrackV1 only uses GOT-10k dataset to train, which only takes two hours on RTX3090.
# PyTorch  

- Build 
```
python  setup.py build_ext --inplace
```
- Prepare data 
```
1. cd xxx/xxx/NanoTrack 

2. mkdir data
Download GOT-10k https://pan.baidu.com/s/10crE2uKR182fA93XRB3jyg password: 5ebm
How to crop GOT-10k https://pan.baidu.com/s/1yzXnRUqjreSeojEQOmluQg  password: un47
Put your training data into data directory 

3. mkdir datasets
Download VOT2018 https://pan.baidu.com/s/1MOWZ5lcxfF0wsgSuj5g4Yw password: e5eh  
Put your testing data into datasets directory 

```
- Select NanoTrackV1
```
file: ./nanotrack/models/head/__init__.py
    from nanotrack.models.head.ban_v1 import UPChannelBAN, DepthwiseBAN

file: ./models/config/configv1.yaml
    WINDOW_INFLUENCE: 0.462
    PENALTY_K: 0.148 
    LR: 0.390
```
- Select NanoTrackV2

```
file: ./nanotrack/models/head/__init__.py
    from nanotrack.models.head.ban_v2 import UPChannelBAN, DepthwiseBAN

file: ./models/config/configv2.yaml
    WINDOW_INFLUENCE: 0.490
    PENALTY_K: 0.150
    LR: 0.385
```

- Select NanoTrackV3

```
file: ./nanotrack/models/head/__init__.py
    from nanotrack.models.head.ban_v3 import UPChannelBAN, DepthwiseBAN

file: ./models/config/configv3.yaml
    WINDOW_INFLUENCE: 0.455
    PENALTY_K: 0.138
    LR: 0.348
```

- Train
```
python ./bin/train.py 
```

- Test 
```
python ./bin/test.py 
```

- Eval
```
python ./bin/eval.py
```

- Search params
```
python ./bin/hp_search.py 
```
```
python ./bin/eval.py \
--tracker_path ./hp_search_result \
--dataset VOT2018 \
--num 4 \
--tracker_name  'checkpoint*'
```

- Calculate flops 
```
python cal_macs_params.py 
```

- Calculate speed
```
python cal_speed.py
```

- PyTorch to ONNX
```
python ./pytorch2onnx.py 
```

- ONNX to NCNN 
```
https://convertmodel.com/
```

# MacOS 

[PC demo](https://www.bilibili.com/video/BV1HY4y1q7B6?spm_id_from=333.999.0.0)


- Modify CMakeList.txt

- Build (Apple M1 CPU) 

    ```
    $ sh make_macos_arm64.sh 
    ```

# Android

[Android demo](https://www.bilibili.com/video/BV1eY4y1p7Cb?spm_id_from=333.999.0.0)

- Modify CMakeList.txt

- [Download](https://pan.baidu.com/s/1Yu1bpSKG-02fC5qekWXcLw)(password: 6cdd) OpenCV and NCNN libraries for Android 
◊
# Reference  

- [LightTrack](https://github.com/researchmm/LightTrack)

- [SiamBAN](https://github.com/hqucv/siamban)

- [SiamTPN](https://github.com/RISC-NYUAD/SiamTPNTracker)

- [SiamAPN&SiamAPN++](https://github.com/vision4robotics/SiamAPN)
