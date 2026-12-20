# Head SE Overnight Run

## Fresh Long Training + Sweep

Recommended command for a fresh overnight run:

```bash
python tools/train_and_sweep_head_se.py \
  --config ./models/config/configv3_got10k_local_head_se.yaml \
  --snapshot-dir ./models/snapshot/head_se_overnight \
  --dataset-root my_got10k \
  --tracker-prefix nanotrack_head_se \
  --run-dir reports/head_se_overnight
```

This will:

1. Train with the SE-head config.
2. Save checkpoints into `./models/snapshot/head_se_overnight`.
3. Pick the latest `checkpoint_e*.pth` after training.
4. Run the GOT-10k tracker parameter sweep.
5. Save logs and summary files into `reports/head_se_overnight`.

Default two-stage sweep:

```text
Coarse PENALTY_K:        0.04, 0.10, 0.16
Coarse WINDOW_INFLUENCE: 0.30, 0.50
Coarse LR:               0.35, 0.45

Sequential fine coordinate search around the current best result:
PENALTY_K:               +/- 0.03
WINDOW_INFLUENCE:        +/- 0.05
LR:                      +/- 0.05
```

Total combinations:

```text
3 * 2 * 2 = 12 coarse + up to 6 fine = up to 18
```

Use `--sweep-mode grid` to run only the Cartesian product supplied through
`--penalty-k`, `--window-influence`, and `--lr`.

The local training configs enable AMP, cuDNN autotuning, pinned-memory
non-blocking transfers, TensorBoard logging every 100 iterations, and
CUDA-synchronized wall-time sampling every 100 iterations.

## Outputs

Main files:

```text
reports/head_se_overnight/logs/train.log
reports/head_se_overnight/logs/*.log
reports/head_se_overnight/configs/*.yaml
reports/head_se_overnight/sweep_results.csv
reports/head_se_overnight/summary.json
```

The CSV is updated after every sweep run, so partial results are preserved if
the process is interrupted.

GOT-10k reports are also written by the existing evaluation code:

```text
reports/GOT-10k/<tracker_name>/performance.json
reports/GOT-10k/<tracker_name>/success_plot.png
```

Tracking results are written to:

```text
results/GOT-10k/<tracker_name>/
```

## Sweep Existing Checkpoint Only

If training already finished and only the sweep is needed:

```bash
python tools/train_and_sweep_head_se.py \
  --skip-train \
  --config ./models/config/configv3_got10k_local_head_se.yaml \
  --checkpoint ./models/snapshot/head_se_overnight/checkpoint_e299.pth \
  --dataset-root my_got10k \
  --tracker-prefix nanotrack_head_se \
  --run-dir reports/head_se_overnight
```

If `--checkpoint` is omitted with `--skip-train`, the script uses the latest
`checkpoint_e*.pth` from the config's `TRAIN.SNAPSHOT_DIR` or from
`--snapshot-dir`.

## Safety

By default, the script refuses to train into a snapshot directory that already
contains `checkpoint_e*.pth` files. This prevents accidental overwrites.

Use a fresh directory:

```bash
--snapshot-dir ./models/snapshot/head_se_overnight
```

Only use this if overwriting or continuing in an existing directory is intended:

```bash
--allow-existing-snapshot
```
