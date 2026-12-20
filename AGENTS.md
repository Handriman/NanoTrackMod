# Repository Guidelines

## Project Structure & Module Organization

NanoTrack is a PyTorch visual object tracking project. Core source lives in `nanotrack/`: model definitions in `nanotrack/models/`, tracking logic in `nanotrack/tracker/`, config in `nanotrack/core/`, and training dataset code in `nanotrack/datasets/`. Entry points are in `bin/` (`train.py`, `test.py`, `eval.py`, `demo.py`). Evaluation helpers are split between `toolkit/` and `got10k/`. Model configs and weights are under `models/`; ONNX exports live in `models/nanotrackv*/`. Local datasets, generated crops, logs, reports, snapshots, and visualizations should be treated as artifacts, not source.

## Build, Test, and Development Commands

- `python setup.py build_ext --inplace` builds the Cython region overlap extension used by evaluation.
- `python bin/train.py --cfg ./models/config/configv3_got10k_local.yaml` starts training with the local GOT-10k config.
- `python bin/test.py --dataset GOT-10k --dataset_root my_got10k --config ./models/config/configv3_got10k_local.yaml --snapshot ./models/snapshot/checkpoint_e49.pth --tracker_name nanotrack_local_e49` runs validation and evaluation.
- `python bin/demo.py --config ./models/config/configv3.yaml --snapshot models/pretrained/nanotrackv3.pth` runs the OpenCV demo.
- `python -m py_compile <files>` is the lightweight syntax check used here.

## Coding Style & Naming Conventions

Use Python 3 syntax with 4-space indentation. Follow the repository’s existing imperative style and keep changes local to the relevant module. Config files use YAML uppercase section names matching `nanotrack/core/config.py`. Model variants follow existing names such as `ban_v1.py`, `ban_v2.py`, and `configv3.yaml`. Prefer explicit device handling with `.to(device)` over hard-coded `.cuda()`.

## Testing Guidelines

Run regression tests with `python -m pytest -q`; `pytest.ini` limits collection to `tests/`. The historical checkpoint audit is opt-in with `python -m pytest -q -m local_checkpoint` and requires trusted local weights. Supplement tests with targeted smoke checks when relevant: compile edited Python files, instantiate `BANDataset`, run a few forward/loss batches, and run one-video tracking with `--skip_eval` before full evaluation. For dataset preparation changes, visually inspect both raw ground truth and prepared `crop511` samples.

## Commit & Pull Request Guidelines

Recent history uses short messages such as `Update README.md`; keep commits concise and action-oriented. Do not commit large local artifacts (`my_got10k/`, `prepared_data/`, `logs/`, `reports/`, `visualizations/`, generated checkpoints) unless explicitly required. PRs should describe the behavior changed, commands run, dataset assumptions, and include screenshots or metric summaries for tracking or visualization changes.

## Security & Configuration Tips

Do not assume CUDA is available; check `torch.cuda.is_available()` at runtime. Keep dataset roots configurable with flags such as `--dataset_root`. Avoid overwriting existing model checkpoints unless the run is intentionally reproducible.
