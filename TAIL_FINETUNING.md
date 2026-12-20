# Validation-Driven Constant-LR Tail Fine-Tuning

The D1 tail is a separate fine-tuning stage shared by baseline,
Asym, MultiBAN-2, and MultiBAN-Lite:

- global learning rate: `5e-4`;
- tail seed: `654321`;
- validation after every completed epoch;
- minimum completed epoch: `e70`;
- maximum completed epoch: `e100`;
- early-stopping patience: 10 consecutive epochs;
- significant AO improvement: at least `0.002`;
- no warm-up and no restoration of the original 60-epoch scheduler;
- model, optimizer momentum, and AMP scaler are restored;
- all main-process and DataLoader RNGs restart from the shared tail seed;
- cuDNN benchmark is disabled for the tail;
- corresponding tail epochs use the same protocol for generating training
  pairs.

The patience counter starts with the first validated tail checkpoint. It
resets only when AO reaches the current significant-improvement reference
plus at least `0.002`. The selected checkpoint is always the maximum observed
AO; SR and then the earlier epoch break an exact AO tie. A validation failure
aborts the run and is never counted as a non-improving epoch.

The source checkpoints and artifact destinations are declared in
`models/config/tail_finetune_D1.yaml`.

## Run all four experiments

Activate the PyTorch environment, then run:

```bash
PYTHONHASHSEED=654321 python tools/run_tail_finetune_suite.py
```

The experiments run sequentially and stop on the first technical failure.
Each model trains and validates until the early-stopping rule fires or e100
is reached.

Inspect the commands without training:

```bash
python tools/run_tail_finetune_suite.py --dry-run
```

Run one or more selected experiments:

```bash
PYTHONHASHSEED=654321 python tools/run_tail_finetune_suite.py \
  --only asym \
  --only multiban_lite
```

New checkpoints are saved under:

```text
models/snapshot/tail_constant_lr5e4_seed654321/<label>/
```

Training logs, metrics, and experiment manifests are saved under:

```text
reports/tail_constant_lr5e4_seed654321/<label>/train_logs/
```

Per-epoch AO/SR/FPS history and the selected checkpoint are saved under:

```text
reports/tail_constant_lr5e4_seed654321/<label>/validation/
```

The primary result is `validation/summary.json`; the readable table is
`validation/checkpoint_selection.md`.

After every completed model, the launcher also updates the cross-model table:

```text
reports/tail_constant_lr5e4_seed654321/suite_summary.md
```

CSV and JSON versions are written beside it.

## Sweep tracker parameters for the selected tail checkpoints

The four selected tail checkpoints (baseline e67, Asym e76, MultiBAN-2 e60,
and MultiBAN-Lite e77) share one sequential tracker-parameter suite. Its
dataset, checkpoints, coarse grids, and fine deltas are declared in
`models/config/track_param_sweep_tail_D1.yaml`.

Start the full sweep on one GPU with:

```bash
python tools/run_track_param_sweep_suite.py
```

After an interruption, continue successful work and retry failed candidates:

```bash
python tools/run_track_param_sweep_suite.py --resume --rerun-failed
```

Use repeatable `--only LABEL` arguments for a subset, `--gpu-id` to select the
visible GPU, and `--num` to control GOT-10k evaluation workers. A validation
only preview is available with `--dry-run`.

Each model runs its config reference, a 27-point coarse grid, and six axis
neighbours around the best reference/coarse result. Progress is saved after
every candidate under
`reports/tail_track_param_sweep_lr5e4_seed654321/`; raw GOT-10k predictions
are isolated in its `results/` subdirectory. Resume is accepted only when the
manifest and the hashed source configs/checkpoints still match the original
run.
