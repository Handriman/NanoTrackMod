# Paper and Jetson experiment scripts

These scripts were prepared for `preparation for the paper.md`. They do not run on
import. Run each command only on the intended host, with local datasets and
checkpoints supplied explicitly. Every output directory must be new; the
scripts refuse to overwrite an existing run. Keep `article_results/` out of
Git.

For classical OpenCV trackers (CSRT, KCF, MOSSE, MIL, MedianFlow, TLD,
Boosting) with the same validation metrics and article figures, see
[OPENCV_CLASSIC.md](OPENCV_CLASSIC.md). `run_opencv_classic.py` collects isolated
runs; `compare_classic.py` compares them with saved NanoTrack desktop runs.

## Automatic matrix for all developed architectures

`run_suite.py` uses [models.json](models.json), which fixes a matching config,
checkpoint, selection rule and comparison group for each model. It includes
the external V3 reference, baseline D1/D2, MultiBAN-2, MultiBAN-Lite, HeadSE
(D1 and historical), both Coordinate Attention variants, MultiScaleFusionNeck,
Asym, ET, and large-backbone variants. The large-backbone + SE entry has no
registered trained checkpoint and is reported as missing until supplied.
Missing files are reported; no checkpoint is selected by filename or timestamp.
To add a new architecture or another trained version, append a registry entry
with a unique `model_id`. Update its checkpoint and config together.

The default invocation **prints a plan only** and creates no outputs:

```bash
python tools/paper/run_suite.py --output article_results/suite_01
```

When ready to launch on the intended machine, add `--execute`:

```bash
# Full desktop collection for every available registered model.
python tools/paper/run_suite.py --output article_results/suite_01 \
  --dataset-root my_got10k/val --device cuda --execute

# Shorter matrix for selected models, with the same video subset for all.
python tools/paper/run_suite.py --output article_results/suite_subset \
  --only baseline multiban2 asym et --stages tracking export complexity \
  --variants split cached_matmul --videos GOT-10k_Val_000001 --execute

# Jetson: export with CPU parity, then benchmark every requested backend.
python tools/paper/run_suite.py --output article_results/jetson_suite_01 \
  --only original_v3 baseline multiban2 multiban_lite asym \
  --stages jetson --variants split cached_matmul \
  --backends opencv_cpu opencv_cuda ort_cuda trt_fp16 --threads 1 --execute
```

CPU is the default PyTorch device. Choose `--device cuda` explicitly for GPU
tracking. The Jetson stage chooses devices through `--backends`; its preflight
uses `--device`. CUDA backends must be available on the target host. Experiments
run sequentially in separate processes to isolate configuration and GPU memory.

The default desktop stages are tracking, diagnostics, synchronized stage
timing, four ONNX variants, ONNX audit, complexity, MultiBAN fusion ablations,
available training history, applicable checkpoint trajectories, and figures.
`--stages` selects a smaller matrix and adds necessary dependencies. `jetson`
adds ONNX export, optional TensorRT engine builds, and tracker measurements.
ONNX parity is checked before dependent benchmarks. Runtime failure is recorded
as a failure, never as low FPS. Optional architecture stages are chosen using
the config, including both MultiBAN heads and Asym's template-conditioned path.
Asym exports retain K/V template tensors for split, merged and cached variants.

Outputs are under `models/<model_id>/`. `plan.json` records all commands,
config/checkpoint hashes and registry identity. `logs/` holds subprocess output;
`status.json` records successes, failures, blocked dependencies and missing
inputs. A failed preflight blocks that model's tasks; a failed export blocks
only that variant's consumers. Other models continue. Ctrl+C stops the suite
and preserves status. Existing suite directories are rejected; choose a new
directory for a retry. The process exits nonzero for failed tasks or missing
registered model inputs, so an incomplete matrix cannot appear fully successful.

`tables/` aggregates successful clean `learned` runs if the selected baseline
succeeds. Diagnostics, stage timings and ablations remain separate from clean
FPS results. Historical models are tagged `overview`, and the original V3 is
tagged `external`; only `controlled` models enter paired baseline comparisons.
The controlled group follows the existing second-series selection report;
review actual training histories before treating it as strictly comparable.
Training history is used only when registered source files exist. To combine
old and tail training histories, supply their sources explicitly in the registry.
Occlusion annotation and system-wide Jetson telemetry still use the individual
commands documented below. The suite never changes Jetson power mode or clocks.

This matrix and its Asym adapters were checked statically only. No suite,
preflight, export, inference, benchmark, or dry-run command was executed during
their preparation; runtime compatibility remains to be validated.

| Model | GOT-10k/complexity | Jetson OpenCV | Jetson TensorRT |
| --- | --- | --- | --- |
| Original NanoTrackV3 | Required, tag `external` | Required | Desired |
| Controlled baseline | Required | Required | Desired |
| MultiBAN-2 | Required, plus four fusion modes | Required | Desired |
| MultiBAN-Lite | Required, plus four fusion modes | Desired | Optional |
| HeadSE, Coordinate Attention, MultiScaleFusionNeck | Required | Optional | Optional |
| AsymNanoTrack, ETHead | If a complete trained checkpoint exists | Optional | Optional |

For original NanoTrackV3 use its original checkpoint and matching config.
The commands below are templates: replace placeholder checkpoint and event
filenames.

## 1. Export and inspect comparable ONNX variants

Use the same config, checkpoint, input sizes and precision for every variant.
`split` is the repository's three-graph execution structure (template,
search, head). `merged` joins search backbone and head. `cached` also moves
static template projections to initialization. `cached_matmul` replaces the two
runtime-weight depthwise convolutions with equivalent window MatMul operations.
The exporter checks each variant with ONNX Runtime CPU against its PyTorch
checkpoint on five random raw-BGR tensors by default. Asym models retain
template K/V inputs in the search graph or merged prediction graph.

```bash
python tools/paper/export_variants.py \
  --config models/config/configv3_base_D1.yaml \
  --checkpoint models/snapshot/BASELINE_CHECKPOINT.pth \
  --variant split --output article_results/exports/baseline_split

python tools/paper/export_variants.py \
  --config models/config/configv3_base_D1.yaml \
  --checkpoint models/snapshot/BASELINE_CHECKPOINT.pth \
  --variant merged --output article_results/exports/baseline_merged

python tools/paper/export_variants.py \
  --config models/config/configv3_base_D1.yaml \
  --checkpoint models/snapshot/BASELINE_CHECKPOINT.pth \
  --variant cached_matmul --output article_results/exports/baseline_cached_matmul

python tools/paper/audit_onnx.py \
  article_results/exports/baseline_split/*.onnx \
  article_results/exports/baseline_cached_matmul/*.onnx \
  --output article_results/onnx_audit.json
```

Run the same matrix for the original NanoTrackV3, controlled baseline,
MultiBAN-2 and optionally MultiBAN-Lite. The audit records operator counts,
shapes, dynamic Conv weights, hashes and file sizes. It checks ONNX structure;
it cannot prove GPU support. `export.json` records numerical parity. For
FP16, also compare representative real crops and full-sequence quality: random
FP32 parity alone does not establish tracking equivalence.

## 2. Jetson ONNX benchmark

`benchmark_onnx.py` runs the repository's crop and tracking equations on the
GOT-10k validation images. Select the runtime explicitly. OpenCV CUDA requires
a build with a CUDA DNN target. The original split head may fail with CUDA
because of variable-weight convolutions; retain the error as evidence. CUDA
ONNX Runtime profiling records node execution providers so CPU fallbacks can
be identified. `summary.csv` contains FPS from mean tracker latency (excludes
image decoding) and sustained FPS over the measured wall-clock span (includes
image decoding and sequence resets). `latency.csv` keeps all frame timings.
New runs retain their own `manifest.json`. Historical Jetson summaries have
incomplete per-run hardware and graph provenance and stay in a separate table.

```bash
python tools/paper/benchmark_onnx.py \
  --export article_results/exports/baseline_split \
  --config models/config/configv3_base_D1.yaml \
  --dataset-root my_got10k/val \
  --model-id baseline --run-id jetson_split_cpu_01 \
  --backend opencv --target cpu --threads 1 --warmup-frames 10 \
  --output article_results/jetson/baseline_split_cpu

python tools/paper/benchmark_onnx.py \
  --export article_results/exports/baseline_cached_matmul \
  --config models/config/configv3_base_D1.yaml \
  --dataset-root my_got10k/val \
  --model-id baseline --run-id jetson_cached_cuda_01 \
  --backend opencv --target cuda --threads 1 --warmup-frames 10 \
  --output article_results/jetson/baseline_cached_cuda

python tools/paper/benchmark_onnx.py \
  --export article_results/exports/baseline_cached_matmul \
  --config models/config/configv3_base_D1.yaml \
  --dataset-root my_got10k/val \
  --model-id baseline --run-id jetson_cached_ort_cuda_01 \
  --backend ort --target cuda --threads 1 --warmup-frames 10 \
  --output article_results/jetson/baseline_cached_ort_cuda
```

The OpenCV `cuda_fp16` target can be tested with `--target cuda_fp16`.
Do not combine runs with different power mode, clocks, TensorRT/OpenCV version,
thread count or input size into one performance comparison. Record power mode
and clocks from `manifest.json`; if `jetson_clocks --show` requires root, log
that limitation. GPU peak memory is **not** measured by this runner. Use
`monitor_jetson.py` or Nsight alongside it and include the raw log, because
Jetson's unified memory makes desktop-style dedicated VRAM accounting
misleading. `monitor_jetson.py` reports peak **system-wide RAM** and GPU busy
percentage, never labels either value as per-process GPU memory:

```bash
python tools/paper/monitor_jetson.py --output article_results/jetson/telemetry_01 -- \
  python tools/paper/benchmark_onnx.py \
  --export article_results/exports/baseline_cached_matmul \
  --config models/config/configv3_base_D1.yaml \
  --dataset-root my_got10k/val --model-id baseline --run-id jetson_monitored_01 \
  --backend opencv --target cuda --threads 1 \
  --output article_results/jetson/baseline_monitored
```

For TensorRT parser/build support and graph latency (separate from tracker FPS):

```bash
python tools/paper/check_tensorrt.py \
  --export article_results/exports/baseline_cached_matmul \
  --precision fp16 --output article_results/jetson/trt_cached_matmul_fp16
```

The script retains each `trtexec` log, engine hash, times and layer profile.
Build engines on the Jetson used for measurement. `trtexec` graph timings are
not full tracker timings. For complete tracker FPS, run the same benchmark
runner with its TensorRT adapter; it uses TensorRT 8.6+/10 named tensor
bindings and PyTorch CUDA buffers. Intermediate tensors cross through Python
between the split engines, so the measurement includes those transfers.
Preserve failed parser logs instead of treating the model as slow:

```bash
python tools/paper/benchmark_onnx.py \
  --export article_results/exports/baseline_cached_matmul \
  --engine-dir article_results/jetson/trt_cached_matmul_fp16 \
  --config models/config/configv3_base_D1.yaml \
  --dataset-root my_got10k/val \
  --model-id baseline --run-id jetson_trt_fp16_01 \
  --backend trt --target cuda --threads 1 \
  --output article_results/jetson/baseline_trt_fp16
```

For the full-frame-padding hypothesis, compare exact crop outputs and median
crop times on representative images:

```bash
python tools/paper/crop_parity.py \
  --images my_got10k/val/GOT-10k_Val_000001/00000001.jpg \
  --output article_results/jetson/crop_parity
```

For the large search windows actually observed on Jetson, sweep their sizes:

```bash
python tools/paper/crop_parity.py \
  --images my_got10k/val/GOT-10k_Val_000001/00000001.jpg \
  --original-sizes 256 512 1024 2048 4096 --model-size 255 \
  --iterations 20 --warmup 3 --threads 1 \
  --output article_results/jetson/crop_candidates_01
```

This compares the actual tracker crop with isolated candidates in
`preprocessing_candidates.py`. `legacy_uint8` preconverts the three padding
values; `roi_opencv` uses ROI-only `copyMakeBorder` and a single contiguous FP32
conversion. Both require pixel equality. `direct_remap` samples the virtual crop
directly into the final resolution and avoids a large intermediate image; its
interpolation can differ, so its error is reported and it is **not** approved
as a tracking replacement. Method order is shuffled with a recorded seed.
CSV results include parity, numeric differences, layout and latency. These
candidates do not change the default tracker pipeline. Synthetic unit parity
checks are not measurements of Jetson speed or full-sequence tracking quality.

After device parity succeeds, `benchmark_onnx.py`, `collect_tracking.py` and `run_suite.py` accept
`--crop-method roi_opencv`. The default remains `legacy`. The optimized path
reuses one contiguous FP32 buffer per model size and is intended for the current
synchronous tracker. The crop method is recorded in manifests and metric CSVs;
the Jetson aggregator retains it. Approximate `direct_remap` is deliberately not
available in the tracking CLI.

For a complete desktop validation run with both native PyTorch weights and ONNX
Runtime CUDA using the optimized crop:

```bash
python tools/paper/run_suite.py \
  --output article_results/pc_pytorch_onnx_roi_01 \
  --run-id pc_pytorch_onnx_roi_01 \
  --dataset-root my_got10k/val \
  --device cuda \
  --stages tracking jetson \
  --variants split cached_matmul \
  --backends ort_cuda \
  --crop-method roi_opencv \
  --threads 1 --warmup-frames 10 \
  --execute
```

The historical `jetson` stage name also works on desktop. For 13 configured
checkpoints this runs 13 native PyTorch trackers and 26 ONNX trackers; all use the
full validation set and the same crop method. The untrained registry entry is
reported as skipped. No TensorRT builds or OpenCV DNN runs are selected.
Native PyTorch predictions are under `models/<model>/tracking/`; ONNX predictions
are under `models/<model>/jetson/<variant>_ort_cuda/`. Common PyTorch tables are in
`tables/`, detailed common ONNX tables in `jetson_tables/`; their manifests/CSVs
record the crop method. PyTorch aggregation also retains crop/warmup metadata.

The suite now forwards `--warmup-frames` to native collection as well as ONNX:
the first 10 updates of each sequence are excluded from both FPS statistics in
this command, while AO/SR still include every valid update. Direct invocation of
`collect_tracking.py` defaults to zero warmup for backward compatibility with its
older CLI; historical desktop suites included all updates in speed measurements.
The PyTorch adapter converts the same reusable contiguous FP32 numpy crop with
`torch.from_numpy(...).to(device)`. It is local to each synchronous tracker and
preserves core tracker defaults elsewhere, including the separate test submission
runner. The full network pipeline can still differ numerically between PyTorch
and ONNX; identical crop semantics do not assert identical final trajectories.

Add `timing` to `--stages` only if separate intrusive PyTorch stage measurements
are needed. These are additional full passes, kept separate from clean tracking
FPS; `--crop-method` applies to them too.

To compare complete trackers on the same existing Jetson engines, without
re-exporting or rebuilding, run this from the repository root in the Jetson venv:

```bash
for crop_method in legacy roi_opencv; do
  python tools/paper/benchmark_onnx.py \
    --export article_results/jetson_full_no_opencv_01/models/multiban_lite/exports/cached_matmul \
    --engine-dir article_results/jetson_full_no_opencv_01/models/multiban_lite/engines/cached_matmul_fp16 \
    --config models/config/configv3_multiban_lite_D1.yaml \
    --dataset-root my_got10k/val --model-id multiban_lite \
    --run-id "crop_${crop_method}_01" --crop-method "$crop_method" \
    --backend trt --target cuda --threads 1 --warmup-frames 10 \
    --tensorrt-python-path /usr/lib/python3.10/dist-packages \
    --videos GOT-10k_Val_000001 GOT-10k_Val_000041 GOT-10k_Val_000106 GOT-10k_Val_000178 \
    --output "article_results/crop_tracker_${crop_method}_01"
done
```

Both output directories must be new. Compare frame/sequence coverage, per-frame
boxes/IoU, AO/SR and the complete tracker latency, not only the crop timer.
The listed videos include expensive windows observed in the original full run.
Use all validation sequences for the final claim. Copy `benchmark_onnx.py`,
`preprocessing_candidates.py` and `common.py` before this direct benchmark;
copy `run_suite.py` and `summarize_jetson.py` too when using the suite/aggregator.

## 3. Accuracy and article tables

`collect_tracking.py` emits `summary.csv`, `per_sequence.csv`, `per_frame.csv`,
`latency.csv`, `loss_episodes.csv`, `success_curve.csv`, a complete manifest and optional selected
frame diagnostics. It uses a fixed SR IoU threshold of 0.5 by default. Frame 0
is initialization and excluded from AO/SR. Frames with `cover.label <= 0` are
excluded when that GOT-10k label is present; the exclusion is recorded in
`per_frame.csv`. Difficulty thresholds are explicit CLI options and must be
kept equal across models. The loss definition is IoU below 0.1 for at least
five consecutive valid frames by default. Occlusion categories require an
independent annotation and are not inferred from box motion.

```bash
python tools/paper/collect_tracking.py \
  --model-id baseline --config models/config/configv3_base_D1.yaml \
  --checkpoint models/snapshot/BASELINE_CHECKPOINT.pth \
  --dataset-root my_got10k/val --device cuda \
  --run-id baseline_quality_01 --selection-rule 'Best validation AO' \
  --output article_results/runs/baseline_quality

python tools/paper/collect_tracking.py \
  --model-id multiban2 --config models/config/configv3_multiban2_D1.yaml \
  --checkpoint models/snapshot/MULTIBAN2_CHECKPOINT.pth \
  --dataset-root my_got10k/val --device cuda \
  --run-id multiban2_quality_01 --selection-rule 'Best validation AO' \
  --capture-frames 20 50 --capture-module branches.0.corr_pw_cls \
  --output article_results/runs/multiban2_diagnostics
```

For clean FPS, omit `--capture-frames` and `--capture-module`. For synchronized
module timings, make a separate run with `--timing-mode stages`. Those hooks
change latency and are marked as such. Selected diagnostic `.npz` files hold
raw logits/boxes, score maps, penalty maps, windowed maps and individual
MultiBAN branch outputs. Module patterns capture extra layer outputs in JSON;
use precise names to avoid large files.

The original NanoTrackV3 must be tagged `--comparison-group external`.
The statistical comparison includes only runs tagged `controlled`.
Run MultiBAN-2 ablations by repeating `collect_tracking.py` on the **same**
checkpoint with `--fusion learned`, `equal`, `branch0` and `branch1`, each in a
new run directory. Branch-only results describe branches of a jointly trained
model; they do not replace separately trained single-branch models.

```bash
python tools/paper/summarize.py \
  article_results/runs/baseline_quality \
  article_results/runs/multiban2_quality \
  --baseline baseline --output article_results/tables

python tools/paper/complexity.py \
  --model-id baseline --config models/config/configv3_base_D1.yaml \
  --checkpoint models/snapshot/BASELINE_CHECKPOINT.pth \
  --export article_results/exports/baseline_split \
  --output article_results/complexity/baseline
```

`summarize.py` writes the paper tables, difficulty groups, top/worst sequence
changes and a paired bootstrap over sequences with a fixed seed. Its bootstrap
estimate weights sequences equally; pooled frame AO weights frames equally.
These two estimands are deliberately distinct. `complexity.py` counts
Conv/Gemm/MatMul MACs only, so its value is a documented lower bound, not
complete hardware work. Keep checkpoint-selection rules and parameter sweeps
out of the final held-out evaluation split.

For occlusion analysis, supply an independently annotated CSV with
`sequence,frame,occlusion`, where labels are `none`, `partial` or `full`.
Pass it to `summarize.py --occlusion-annotations annotations.csv`. Unlabelled
frames stay out of that breakdown. No script infers occlusion from box motion.

To compare the four MultiBAN fusion modes, run the same checkpoint and config
four times with `--fusion learned`, `equal`, `branch0`, `branch1`, then:

```bash
python tools/paper/multiban_ablation.py \
  --learned article_results/runs/mb_learned \
  --equal article_results/runs/mb_equal \
  --branch0 article_results/runs/mb_branch0 \
  --branch1 article_results/runs/mb_branch1 \
  --output article_results/ablations/multiban2
```

For figures and per-architecture diagnostics, make a separate capture run
with the **same frame indices** for every model. The collector records SE
coefficients plus a same-feature SE-disabled response, Coordinate Attention
height/width coefficients, fusion-neck weights, Asym modulation statistics,
ET expert weights, and MultiBAN branch outputs. Captures affect speed and
should never be used as FPS measurements. Then:

```bash
python tools/paper/make_figures.py \
  --per-frame article_results/runs/multiban2_diagnostics/per_frame.csv \
  --diagnostics article_results/runs/multiban2_diagnostics \
  --sequences GOT-10k_Val_000001 \
  --output article_results/figures/multiban2

python tools/paper/summarize_diagnostics.py \
  article_results/runs/multiban2_diagnostics \
  --output article_results/diagnostics_summary
```

Training history already exists for several models as `training_metrics.csv`
and TensorBoard events. This extractor keeps raw and deduplicated values and
draws loss/LR curves from recorded epoch values. Validation AO/SR by epoch
must be supplied independently as `epoch,ao,sr` CSV if it exists; also pass
`--validation-sr-threshold` when using that file:

```bash
python tools/paper/training_history.py \
  --model-id multiban2 --checkpoint-id CHECKPOINT_SHA256 \
  --run-id training_01 \
  --epoch-csv reports/multiban2_D1_seed123456/train_logs/training_metrics.csv \
  --event reports/multiban2_D1_seed123456/train_logs/events.out.tfevents.EXACT_FILE \
  --output article_results/training/multiban2
```

If per-epoch checkpoints exist, `checkpoint_trajectory.py` extracts
MultiBAN classification/localization weights, MultiScaleFusionNeck weights and
Asym residual coefficients at each saved epoch. Only supplied epochs appear:

```bash
python tools/paper/checkpoint_trajectory.py \
  models/snapshot/multiban2_D1/checkpoint_e*.pth \
  --model-id multiban2 --run-id training_01 \
  --config models/config/configv3_multiban2_D1.yaml \
  --output article_results/training/multiban2_checkpoint_trajectory
```

Saved Jetson summaries can be normalized without treating them as a new
controlled experiment:

```bash
python tools/paper/import_jetson_reports.py \
  reports/jetson_tests/all_architectures_onnx_cpu/summary.json \
  reports/jetson_tests/all_architectures_ort_cuda_graph/summary.json \
  reports/jetson_tests/onnx_gpu_modes/summary.json \
  --output article_results/historical_jetson
```

The scripts cannot recover missing training histories, occlusion labels,
unrecorded seeds, or true per-process GPU memory from aggregate Jetson RAM
telemetry. Leave those values unknown unless an independent source exists.

## Jetson backend troubleshooting

`trtexec` and the TensorRT Python module are separate installations. A working
engine build does not prove that `import tensorrt` works in the active virtual
environment. On the Jetson, check the system interpreter without running a
benchmark:

```bash
/usr/bin/python3 -c 'import tensorrt; print(tensorrt.__version__); print(tensorrt.__file__)'
python -c 'import sys; print(sys.executable); print(sys.version)'
```

If compatible bindings are already installed for the same Python ABI, pass
their **parent package directory** using `--tensorrt-python-path` to either
`run_suite.py` or `benchmark_onnx.py`. For a module located at
`/usr/lib/python3.10/dist-packages/tensorrt/__init__.py`, the argument is
`--tensorrt-python-path /usr/lib/python3.10/dist-packages`. The directory is
appended after the active environment's packages; it does not replace them.
If the system import fails, this option cannot install missing bindings.

OpenCV 4.10 CUDA can reject the `split` prediction graph's runtime-weight Conv
with `!blobs.empty()` in `initCUDA`. Preserve that result as a backend limitation;
use `cached_matmul` for a graph without these dynamic convolutions. OpenCV CUDA
availability alone does not establish support for every graph. Keep cuDNN
version warnings in the logs for investigating any further CUDA failures.

ORT session profiles use separate graph-specific absolute prefixes so sessions
created in the same second cannot collide. Older runs can have complete CSV
metrics but a failed status while finishing their profiles. Treat those as
partial runs: profiles may be overwritten and CPU fallback cannot be fully
audited from the remaining file.

Full ORT benchmarks now disable node-event profiling by default. Long profiles
can reach the event limit and consume substantial RAM during collection or
finalization; a process killed with signal 9 requires kernel/OOM logs to confirm
the reason. Use `--ort-profile --videos GOT-10k_Val_000001` only for a separate
short diagnostic run. Profiles affect timings and should not be mixed with
unprofiled FPS measurements.

Jetson-only suites write common `tables/summary.csv`, `per_sequence.csv`,
`per_frame.csv`, `latency.csv`, `models_manifest.csv`, `run_status.csv` and
`sources.json`. A mixed desktop+Jetson suite puts this set in `jetson_tables/`
to preserve the desktop tables. Each row carries model, backend, variant and
suite job status; failed jobs' saved CSVs are never silently marked successful.
Architecture diagnostics, ablations and training history belong to desktop
stages and are not created by `--stages jetson`.

Existing copied suites can be aggregated without new inference or engine builds:

```bash
python tools/paper/summarize_jetson.py article_results/jetson_full_no_opencv_01 \
  --output article_results/jetson_full_no_opencv_01/tables
```

Choose a new output if that folder already exists. Old ORT manifests lacking
`ort_profiling` are identified as profiled because that was the runner's previous
behavior. `suite_job_status=failed` and missing provider-profile metadata must
remain visible when analyzing old results, even when all metric CSVs exist.

## Two complete Jetson runs to compare preprocessing

Run the following on Jetson after updating `tools/paper/`, with the registry's
configs/checkpoints and the complete raw GOT-10k validation set available:

```bash
python tools/paper/run_crop_comparison.py \
  --output article_results/jetson_crop_full_01 \
  --dataset-root my_got10k/val \
  --tensorrt-python-path /usr/lib/python3.10/dist-packages \
  --threads 1 \
  --execute
```

The default selection is all 13 registered models with configured checkpoints;
the untrained `backbone_large_s16_head_se` entry is reported as excluded. Missing
checkpoint/config files are reported by the first suite, not silently replaced.
Both runs cover every validation sequence, `split` and `cached_matmul`, and
ONNX Runtime CUDA plus TensorRT FP16. There are 52 tracking jobs per run (104 in
total); export and the 26 TensorRT builds happen only in the first run. ORT
node-event profiling stays disabled. OpenCV DNN is not selected. OpenCV still
performs image decoding and crop/resize operations.

The runs execute sequentially: first `legacy`, then `roi_opencv`. The second
uses the exact ONNX files and TensorRT engines created by the first. Individual
job failures are recorded and remaining jobs continue; unsuccessful artifact
dependencies block the affected second-run jobs. Ctrl+C stops the paired run.
Use a new output directory each time. Omit `--execute` to print the command and
selection without launching subprocesses or creating outputs. Optional `--only`
and `--videos` restrict both runs identically for a smoke test.

Results are saved under:

```text
jetson_crop_full_01/
  status.json                 # Overall progress, exclusions, final status
  legacy/                     # First suite, exports, engines, logs, tables/
  roi_opencv/                 # Second benchmarks, logs, tables/, artifact references
  comparisons.csv             # FPS, preprocessing time, speedups, AO/SR deltas
```

Keep `legacy/` with the results: the second plan references its graphs/engines.
Each suite has its own `status.json`, per-frame metrics and aggregated tables.
The comparison validates job success, artifact hashes, runtime settings and frame
coverage; failed or mismatched pairs remain visible with a reason and no speedup
claim. It does not assert identical predicted boxes: AO/SR deltas must also be
inspected. These are full Jetson runtime/quality runs; desktop-only architecture,
ablation and training-history stages are not repeated. Keep power mode, clocks
and cooling consistent and record device conditions for interpreting timings.

## TensorRT FP16 repeatability with fixed engines

Identical checkpoints and ONNX hashes do not imply identical TensorRT engines.
Compare `engine_hashes` first. Independent builds can select different algorithms;
different serialized-engine hashes alone do not establish different algorithms,
because serialization can also differ for other reasons.

To repeat the three reported sensitive sequences in fresh Python processes,
using the current suite's existing engines without any rebuild:

```bash
python tools/paper/check_trt_reproducibility.py \
  --suite article_results/jetson_crop_full_01/legacy \
  --output article_results/trt_repro_01 \
  --dataset-root my_got10k/val \
  --tensorrt-python-path /usr/lib/python3.10/dist-packages \
  --execute
```

Default: baseline/000062, multiban2/000175, original_v3/000021; both `split` and
`cached_matmul`; three repeats; one thread; legacy crop in all runs. This produces
18 short tracking jobs and retains predictions from initialization onward.
It does not modify the old results, rebuild engines or change numerical settings.
The same engine is loaded in a new process for each repeat.

If the previous suite's engine files remain available on the SAME Jetson, add:

```text
--compare-suite article_results/jetson_full_no_opencv_01
```

This produces 36 jobs, interleaving A/B for each repeat. It uses the current
config, identical current ONNX files and the same current preprocessing/runtime
code for both engine sets; checkpoint/config/graph identities and actual engine
hashes must match the recorded manifests. Existing FP16 engine files and their
runtime manifests are required. Keep both engine sets on the software/GPU stack
where they are compatible; this option cannot recreate missing old engines.

`plan.json` records exact engine hashes; `status.json` records failures. The
result `comparisons.csv` includes within-engine repeats and cross-engine pairs,
exact bbox/IoU equality, first divergent frame, max bbox difference and AO delta.
Quality differences do not make the script exit unsuccessfully: inspect
`exact_predictions`; `comparable=False` or failed status invalidates a comparison.
After copying results back, `--analyze-only --output ...` refreshes comparisons
without running inference. Without `--execute`, the normal command only validates
artifacts and prints the job count, creating no output directory.

Interpretation:

- Same engine repeats match, old/new engines differ in the same current pipeline:
  variation is associated with the compiled engines, not repeated execution of
  the same artifact. This does not identify the responsible layer or tactic.
- Same engine repeats differ: investigate runtime/buffer ownership, software/GPU
  environment and numerical determinism. A subsequent fixed-input graph replay
  would separate layer outputs from tracking feedback; this script measures the
  complete tracker and does not itself perform that replay.
- Both engine sets match in the current pipeline, despite old/new saved CSVs
  differing: investigate differences in historical software/input processing.
- An incompatible old engine or a failed job is inconclusive, not evidence of
  nondeterminism.

NVIDIA documents build-time algorithm variability and runtime determinism with
exceptions in [How TensorRT Works](https://docs.nvidia.com/deeplearning/tensorrt/latest/architecture/how-trt-works.html).
Reproducible-build APIs depend on TensorRT version; do not apply current editable
cache examples blindly to the installed TensorRT 10.3. First establish whether
existing fixed engines repeat correctly. Retaining the measured engine files
and hashes is the immediate reproducibility measure.

## Held-out GOT-10k test accuracy on a desktop

`run_suite.py`/`collect_tracking.py` evaluate validation with full ground truth;
they must not be pointed at hidden-label test sequences. The old toolkit loader
used by `bin/test.py` also selects `val` explicitly. Use the separate test runner:

```bash
python tools/paper/run_got10k_test.py \
  --dataset-root my_got10k/test \
  --output article_results/got10k_test_pc_01 \
  --device cuda \
  --execute
```

It selects all 13 registered checkpoints, excluding the entry without a trained
checkpoint; missing configured files cause an error. Each model runs in a fresh
process, in PyTorch FP32, with TF32/autocast disabled and three repetitions per
sequence. The runner checks all 180 test folders and reads only each sequence's
initial box, then tracks all images without subsequent GT. Set `--device cpu`
when CUDA is unavailable. Without `--execute` it checks inputs but starts no
models and creates no outputs. No engine builds, speed stages or uploads occur.

`submissions/<model_id>.zip` contains per-sequence `<sequence>_001.txt`, `_002.txt`,
`_003.txt` and `<sequence>_time.txt` (three columns). `results/` retains uncompressed
predictions. `plan.json`, `manifests/`, `logs/` and `status.json` retain model/input
identities, environment and job outcomes. Use a new output each time. Only submit
archives from successful jobs. The script prepares archives locally; it never
submits them or computes invented test AO/SR.

GOT-10k test labels are hidden: upload each ZIP manually to the benchmark server
to obtain AO/SR metrics, as described by the
[official toolkit](https://github.com/got-10k/toolkit#how-to-evaluate-performance).
Keep checkpoints/configs fixed after validation selection; do not use test scores
to tune tracking parameters or choose epochs. These results evaluate desktop
PyTorch FP32 accuracy, and do not establish TensorRT FP16 accuracy. Keep the
external `original_v3` model's different training provenance explicit in the paper.

These commands were prepared without executing the experimental scripts.
Before citing results, inspect each manifest and parity report, then run the
same matrix under recorded conditions on the target machines.
