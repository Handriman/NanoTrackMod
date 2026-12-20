# AsymNanoTrack-BAN D1

The D1 experiment is defined by
`models/config/configv3_asym_D1.yaml`. It trains for 60 epochs on GOT-10k
only, uses seed `123456`, starts from the audited ImageNet MobileNetV3
checkpoint, and keeps the baseline neck, `DepthwiseBAN`, losses, and tracking
parameters unchanged.

## Preflight and training

Run the complete fixed-batch preflight before the long run:

```bash
python tools/test_asym_preflight.py \
  --config models/config/configv3_asym_D1.yaml \
  --steps 60 --window 20 \
  --report reports/asym_preflight.json
```

The report contains fixed intermediate shapes, alpha-zero baseline
equivalence, full modulation gradient checks, the last 20 overfit steps,
collapse decisions, and attention diagnostics. The differential ImageNet
audit is saved next to it.

Then run the varied-batch production pilot before committing to 60 epochs:

```bash
python tools/test_asym_varied_pilot.py \
  --config models/config/configv3_asym_D1.yaml \
  --steps 1000 --batch-size 64 \
  --report reports/asym_varied_pilot.json
```

The pilot uses the production SGD groups and AMP setting. It checks that the
contribution ratio is usually below `0.5`, values above `1.0` are not
sustained, alpha stays below `0.3`, no abrupt loss spikes occur, and all four
attention heads do not remain saturated together. Q/K are initialized once
with gain `0.1` and train at `0.1 × BASE_LR`; V/PW/DW use `BASE_LR`, while
alpha uses `0.01 × BASE_LR` with no weight decay.

Start the 60-epoch run with the repository default seed:

```bash
python bin/train.py \
  --cfg models/config/configv3_asym_D1.yaml \
  --seed 123456
```

The log directory receives the resolved experiment manifest, differential
ImageNet audit, TensorBoard diagnostics, and per-epoch CSV metrics. Each
checkpoint records the seed and source config. At epoch 10 the optimizer is
rebuilt with `features` enabled and existing momentum is retained; the alpha
group remains decay-free.

## Static FP32 ONNX and OpenCV parity

```bash
python pytorch2onnx.py \
  --config models/config/configv3_asym_D1.yaml \
  --snapshot models/snapshot/asym_nanotrack_ban_D1/checkpoint_e60.pth \
  --output-dir models/asym_nanotrack_ban_D1 \
  --verify --parity-report reports/asym_onnx_parity.json
```

This writes `template_encoder.onnx`, `search_encoder.onnx`, and
`prediction.onnx`. All graphs are static FP32 with batch one; no dynamic axes
or autocast are used.

One-video OpenCV-DNN smoke test:

```bash
python bin/test_onnx_opencv.py \
  --dataset GOT-10k --dataset_root my_got10k \
  --config models/config/configv3_asym_D1.yaml \
  --template-encoder models/asym_nanotrack_ban_D1/template_encoder.onnx \
  --search-encoder models/asym_nanotrack_ban_D1/search_encoder.onnx \
  --prediction models/asym_nanotrack_ban_D1/prediction.onnx \
  --video GOT-10k_Val_000001 --skip_eval \
  --tracker_name asym_d1_onnx
```

## Fresh FPS and quality evaluation

Measure baseline and Asym with the same runner, device, warmup, and iteration
count. Each report includes neural graph-only and full tracker-loop FPS.

```bash
python tools/profile_tracker.py \
  --config models/config/configv3_base_D1.yaml \
  --snapshot models/snapshot/baseline_3/checkpoint_e60.pth \
  --report reports/baseline_fps.json

python tools/profile_tracker.py \
  --config models/config/configv3_asym_D1.yaml \
  --snapshot models/snapshot/asym_nanotrack_ban_D1/checkpoint_e60.pth \
  --baseline-report reports/baseline_fps.json \
  --report reports/asym_fps.json
```

The performance gate is an Asym/baseline FPS ratio of at least `0.82`. The
115 FPS figure is only reported as a secondary reference when the same runner
places baseline near 139 FPS.

The bounded evaluator always runs fixed D1 first. It only starts the 12-run
coarse and six-run fine sweep when fixed AO is at least `0.6692`:

```bash
python tools/sweep_track_params.py \
  --base-config models/config/configv3_asym_D1.yaml \
  --snapshot models/snapshot/asym_nanotrack_ban_D1/checkpoint_e60.pth \
  --dataset-root my_got10k \
  --out reports/asym_track_param_sweep.csv
```

`tools/summarize_asym_results.py` combines that CSV with the two fresh FPS
reports and compares the selected result against baseline `0.6792/0.8154`
and MultiBAN-2 `0.7014/0.8348`.
