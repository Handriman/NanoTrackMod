# MultiBAN-2 Experiment

The implementation uses independent `DepthwiseBAN` branches over MobileNetV3
levels 8 and 9. Classification logits are fused before `log_softmax`;
positive bbox distances are fused after each branch's exponential activation.

## Deterministic integration check

This caches four batches with all random augmentations disabled, freezes
BatchNorm statistics for the tiny diagnostic batch, and trains the neck/head
for 300 steps:

```bash
python tools/test_multiban_overfit.py \
  --config models/config/configv3_multiban2_D1.yaml \
  --steps 300 \
  --num-batches 4 \
  --batch-size 2 \
  --report reports/multiban2_D1/overfit_report.json
```

## Five-epoch stability pilot

`TRAIN.EPOCH` remains 60, so the scheduler is identical to the full run. The
new command-line limit only stops the process after five completed epochs.

```bash
python bin/train.py \
  --cfg models/config/configv3_multiban2_D1.yaml \
  --seed 123456 \
  --stop-after-epoch 5 \
  --snapshot-dir models/snapshot/multiban2_D1_pilot \
  --log-dir reports/multiban2_D1_pilot/train_logs
```

The pilot is accepted on finite/stable losses, gradients in both branches and
the adapter, non-collapsed fusion weights, acceptable peak VRAM, and acceptable
iteration time. It is not evaluated for AO/SR.

## Full training

```bash
python bin/train.py \
  --cfg models/config/configv3_multiban2_D1.yaml \
  --seed 123456
```

Fusion weights, entropy, logit gaps, sampled branch gradient shares, feature
statistics, timing, and peak VRAM are written to the training logs/TensorBoard.

## Checkpoint ablations

Use the same checkpoint with `--multiban-mode` set to one of:

- `learned`: learned classification and localization fusion weights;
- `equal`: equal weights;
- `branch0`: intermediate level 8 only;
- `branch1`: deep level 9 only;
- `logloc`: learned weights with logarithmic localization fusion.

Example:

```bash
python bin/test.py \
  --dataset GOT-10k \
  --dataset_root my_got10k \
  --config models/config/configv3_multiban2_D1.yaml \
  --snapshot models/snapshot/multiban2_D1/checkpoint_e59.pth \
  --tracker_name multiban2_branch1 \
  --multiban-mode branch1
```

## Profiling and export

```bash
python tools/profile_tracker.py \
  --config models/config/configv3_multiban2_D1.yaml \
  --snapshot models/snapshot/multiban2_D1/checkpoint_e59.pth \
  --report reports/multiban2_D1/profile.json

python pytorch2onnx.py \
  --config models/config/configv3_multiban2_D1.yaml \
  --snapshot models/snapshot/multiban2_D1/checkpoint_e59.pth \
  --output-dir models/onnx/multiban2_D1 \
  --verify
```

OpenCV DNN requires separate static backbone graphs for template and search:

```bash
python bin/test_onnx_opencv.py \
  --dataset GOT-10k \
  --dataset_root my_got10k \
  --config models/config/configv3_multiban2_D1.yaml \
  --backbone models/onnx/multiban2_D1/nanotrack_backbone.onnx \
  --template-backbone models/onnx/multiban2_D1/nanotrack_backbone_template.onnx \
  --head models/onnx/multiban2_D1/nanotrack_head.onnx \
  --tracker_name multiban2_D1_onnx
```

If early fusion collapse prevents a useful pilot, set
`BAN.KWARGS.equal_fusion_warmup_epochs: 5` for the single allowed corrective
run. The default remains zero.
