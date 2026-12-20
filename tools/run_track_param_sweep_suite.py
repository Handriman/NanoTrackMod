#!/usr/bin/env python3
"""Run the four-model D1 tracker-parameter sweep sequentially."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
GOT_REPORTS_ROOT = REPOSITORY_ROOT / "reports" / "GOT-10k"
DEFAULT_MANIFEST = "models/config/track_param_sweep_tail_D1.yaml"
STATE_VERSION = 1
PARAMETER_KEYS = ("PENALTY_K", "WINDOW_INFLUENCE", "LR")
ROW_FIELDS = [
    "label", "candidate_id", "order", "stage", "status", "tracker_name",
    "penalty_k", "window_influence", "track_lr", "ao", "sr", "fps",
    "returncode", "attempts", "checkpoint", "config", "log", "report",
    "error",
]


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    order: int
    stage: str
    penalty_k: float
    window_influence: float
    track_lr: float


@dataclass(frozen=True)
class ModelSweep:
    label: str
    config_path: Path
    checkpoint_path: Path
    base_config: dict[str, Any]
    reference: tuple[float, float, float]
    grid: dict[str, tuple[float, float, float]]
    fine_delta: dict[str, float]


@dataclass(frozen=True)
class SweepSuite:
    manifest_path: Path
    manifest_hash: str
    dataset: str
    dataset_root: Path
    report_dir: Path
    results_dir: Path
    tracker_prefix: str
    models: tuple[ModelSweep, ...]
    identity: dict[str, Any]


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = REPOSITORY_ROOT / path
    return path.resolve()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _explicit_path(raw: Any, field: str) -> Path:
    value = str(raw)
    if any(character in value for character in "*?[]"):
        raise ValueError(f"{field} must be one explicit path, not a pattern: {value}")
    return resolve_path(value)


def _number(value: Any, field: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{field} must be numeric") from error
    if not math.isfinite(result):
        raise ValueError(f"{field} must be finite")
    return result


def _validate_point(point: tuple[float, float, float], field: str) -> None:
    penalty_k, window_influence, track_lr = point
    if penalty_k <= 0:
        raise ValueError(f"{field} PENALTY_K must be greater than zero")
    if not 0 <= window_influence <= 1:
        raise ValueError(f"{field} WINDOW_INFLUENCE must be in [0, 1]")
    if track_lr <= 0:
        raise ValueError(f"{field} LR must be greater than zero")


def _load_model(raw: Any, labels: set[str]) -> ModelSweep:
    if not isinstance(raw, dict):
        raise ValueError("each MODELS entry must be a mapping")
    label = str(raw.get("LABEL", "")).strip()
    if not label:
        raise ValueError("each model requires LABEL")
    if label in labels:
        raise ValueError(f"duplicate model label: {label}")
    labels.add(label)

    config_path = _explicit_path(raw.get("CONFIG", ""), f"{label} CONFIG")
    checkpoint_path = _explicit_path(
        raw.get("CHECKPOINT", ""), f"{label} CHECKPOINT")
    if not config_path.is_file():
        raise ValueError(f"config does not exist: {config_path}")
    if not checkpoint_path.is_file():
        raise ValueError(f"checkpoint does not exist: {checkpoint_path}")
    with config_path.open(encoding="utf-8") as source:
        base_config = yaml.safe_load(source)
    if not isinstance(base_config, dict) or not isinstance(
            base_config.get("TRACK"), dict):
        raise ValueError(f"{label} config requires a TRACK mapping")
    track = base_config["TRACK"]
    try:
        reference = tuple(
            _number(track[key], f"{label} TRACK.{key}")
            for key in PARAMETER_KEYS)
    except KeyError as error:
        raise ValueError(
            f"{label} config is missing TRACK.{error.args[0]}") from error
    _validate_point(reference, f"{label} reference")

    raw_grid = raw.get("GRID")
    raw_delta = raw.get("FINE_DELTA")
    if not isinstance(raw_grid, dict) or not isinstance(raw_delta, dict):
        raise ValueError(f"{label} requires GRID and FINE_DELTA mappings")
    grid: dict[str, tuple[float, float, float]] = {}
    fine_delta: dict[str, float] = {}
    for key in PARAMETER_KEYS:
        values = raw_grid.get(key)
        if not isinstance(values, list) or len(values) != 3:
            raise ValueError(f"{label} GRID.{key} must contain exactly 3 values")
        parsed = tuple(
            _number(value, f"{label} GRID.{key}") for value in values)
        if len(set(parsed)) != 3:
            raise ValueError(f"{label} GRID.{key} values must be unique")
        grid[key] = parsed
        delta = _number(raw_delta.get(key), f"{label} FINE_DELTA.{key}")
        if delta <= 0:
            raise ValueError(f"{label} FINE_DELTA.{key} must be positive")
        fine_delta[key] = delta

    for point in itertools.product(*(grid[key] for key in PARAMETER_KEYS)):
        _validate_point(point, f"{label} coarse grid")

    # Every possible reference/coarse winner must have both axis neighbours.
    possible = [reference]
    possible.extend(itertools.product(*(grid[key] for key in PARAMETER_KEYS)))
    for point in possible:
        for axis, key in enumerate(PARAMETER_KEYS):
            for direction in (-1.0, 1.0):
                neighbour = list(point)
                neighbour[axis] += direction * fine_delta[key]
                _validate_point(tuple(neighbour), f"{label} fine neighbour")

    return ModelSweep(
        label=label,
        config_path=config_path,
        checkpoint_path=checkpoint_path,
        base_config=base_config,
        reference=reference,
        grid=grid,
        fine_delta=fine_delta,
    )


def load_manifest(path: str | Path) -> SweepSuite:
    manifest_path = resolve_path(path)
    if not manifest_path.is_file():
        raise ValueError(f"manifest does not exist: {manifest_path}")
    with manifest_path.open(encoding="utf-8") as source:
        manifest = yaml.safe_load(source)
    if not isinstance(manifest, dict):
        raise ValueError("manifest must be a YAML mapping")
    raw_suite = manifest.get("SWEEP")
    raw_models = manifest.get("MODELS")
    if not isinstance(raw_suite, dict) or not isinstance(raw_models, list):
        raise ValueError("manifest requires SWEEP and MODELS")
    if not raw_models:
        raise ValueError("manifest MODELS must not be empty")

    dataset = str(raw_suite.get("DATASET", "GOT-10k"))
    if dataset != "GOT-10k":
        raise ValueError("this suite supports only the GOT-10k dataset")
    dataset_root = _explicit_path(
        raw_suite.get("DATASET_ROOT", "my_got10k"), "DATASET_ROOT")
    report_dir = _explicit_path(raw_suite.get("REPORT_DIR", ""), "REPORT_DIR")
    results_dir = _explicit_path(
        raw_suite.get("RESULTS_DIR", report_dir / "results"), "RESULTS_DIR")
    tracker_prefix = str(raw_suite.get("TRACKER_PREFIX", "tail_d1_sweep")).strip()
    if not dataset_root.is_dir():
        raise ValueError(f"dataset root does not exist: {dataset_root}")
    if not tracker_prefix or not all(
            character.isalnum() or character in "_-" for character in tracker_prefix):
        raise ValueError("TRACKER_PREFIX must contain only letters, digits, '_' or '-'")
    if results_dir != report_dir / "results":
        raise ValueError("RESULTS_DIR must be REPORT_DIR/results")

    labels: set[str] = set()
    models = tuple(_load_model(raw, labels) for raw in raw_models)
    inputs = []
    for model in models:
        inputs.append({
            "label": model.label,
            "config": str(model.config_path),
            "config_sha256": sha256_file(model.config_path),
            "checkpoint": str(model.checkpoint_path),
            "checkpoint_sha256": sha256_file(model.checkpoint_path),
        })
    manifest_hash = sha256_file(manifest_path)
    identity = {
        "version": STATE_VERSION,
        "manifest_sha256": manifest_hash,
        "inputs": inputs,
    }
    return SweepSuite(
        manifest_path=manifest_path,
        manifest_hash=manifest_hash,
        dataset=dataset,
        dataset_root=dataset_root,
        report_dir=report_dir,
        results_dir=results_dir,
        tracker_prefix=tracker_prefix,
        models=models,
        identity=identity,
    )


def initial_candidates(model: ModelSweep) -> list[Candidate]:
    candidates = [Candidate("reference", 0, "reference", *model.reference)]
    combinations = itertools.product(*(model.grid[key] for key in PARAMETER_KEYS))
    for index, point in enumerate(combinations, 1):
        candidates.append(Candidate(
            f"coarse_{index:03d}", index, "coarse", *point))
    if len(candidates) != 28:
        raise RuntimeError("reference plus coarse grid must contain 28 candidates")
    return candidates


def fine_candidates(model: ModelSweep, center: dict[str, Any]) -> list[Candidate]:
    point = [
        float(center["penalty_k"]),
        float(center["window_influence"]),
        float(center["track_lr"]),
    ]
    candidates = []
    for axis, key in enumerate(PARAMETER_KEYS):
        for direction in (-1.0, 1.0):
            neighbour = list(point)
            neighbour[axis] += direction * model.fine_delta[key]
            values = tuple(round(value, 10) for value in neighbour)
            _validate_point(values, f"{model.label} fine candidate")
            index = len(candidates) + 1
            candidates.append(Candidate(
                f"fine_{index:03d}", 27 + index, "fine", *values))
    if len(candidates) != 6:
        raise RuntimeError("fine stage must contain exactly 6 candidates")
    return candidates


def best_row(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    valid = [row for row in rows if row.get("status") == "success"]
    if not valid:
        return None
    return max(valid, key=lambda row: (
        float(row["ao"]), float(row["sr"]), -int(row["order"])))


def _atomic_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def _rows_for_model(state: dict[str, Any], label: str) -> list[dict[str, Any]]:
    return [row for row in state["rows"] if row["label"] == label]


def _model_summary(model: ModelSweep, state: dict[str, Any]) -> dict[str, Any]:
    rows = _rows_for_model(state, model.label)
    reference = next(
        (row for row in rows if row["candidate_id"] == "reference"), None)
    attempted = len(rows)
    failures = sum(row["status"] == "failed" for row in rows)
    if reference is None:
        status = "pending"
    elif reference["status"] == "failed":
        status = "skipped_reference"
    elif attempted == 34:
        status = "completed_with_failures" if failures else "completed"
    else:
        status = "running"
    best = best_row(rows)
    return {
        "label": model.label,
        "status": status,
        "attempted": attempted,
        "successful": attempted - failures,
        "failed": failures,
        "skipped": 33 if status == "skipped_reference" else 0,
        "best": None if best is None else {
            key: best[key] for key in (
                "candidate_id", "stage", "tracker_name", "penalty_k",
                "window_influence", "track_lr", "ao", "sr", "fps")
        },
    }


def persist_suite(suite: SweepSuite, state: dict[str, Any]) -> None:
    ordered_rows = []
    for model in suite.models:
        ordered_rows.extend(sorted(
            _rows_for_model(state, model.label), key=lambda row: row["order"]))
    state["rows"] = ordered_rows
    _atomic_text(
        suite.report_dir / "progress.json",
        json.dumps(state, indent=2, sort_keys=True) + "\n")

    csv_path = suite.report_dir / "sweep_results.csv"
    csv_temporary = csv_path.with_name(csv_path.name + ".tmp")
    with csv_temporary.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=ROW_FIELDS)
        writer.writeheader()
        writer.writerows({field: row.get(field) for field in ROW_FIELDS}
                         for row in ordered_rows)
    csv_temporary.replace(csv_path)

    summaries = [_model_summary(model, state) for model in suite.models]
    summary = {
        "manifest_sha256": suite.manifest_hash,
        "budget_per_model": 34,
        "maximum_runs": 34 * len(suite.models),
        "models": summaries,
    }
    _atomic_text(
        suite.report_dir / "suite_summary.json",
        json.dumps(summary, indent=2, sort_keys=True) + "\n")
    lines = [
        "# Tail D1 tracker-parameter sweep", "",
        "| Model | Status | Runs | Failed | Best AO | Best SR | PK / WI / LR |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for item in summaries:
        best = item["best"]
        if best is None:
            ao = sr = parameters = "-"
        else:
            ao = format(best["ao"], ".12g")
            sr = format(best["sr"], ".12g")
            parameters = "{} / {} / {}".format(
                best["penalty_k"], best["window_influence"], best["track_lr"])
        lines.append(
            "| {label} | {status} | {attempted}/34 | {failed} | {ao} | {sr} | "
            "{parameters} |".format(ao=ao, sr=sr, parameters=parameters, **item))
    _atomic_text(suite.report_dir / "suite_summary.md", "\n".join(lines) + "\n")


def _load_or_create_state(
        suite: SweepSuite, resume: bool, dry_run: bool) -> dict[str, Any]:
    state_path = suite.report_dir / "progress.json"
    if resume:
        if not state_path.is_file():
            raise ValueError(f"cannot resume; progress file does not exist: {state_path}")
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("identity") != suite.identity:
            raise ValueError(
                "resume identity mismatch: manifest, config, or checkpoint changed")
        if not dry_run:
            suite.results_dir.mkdir(parents=True, exist_ok=True)
            saved_manifest = suite.report_dir / "manifest.yaml"
            if not saved_manifest.exists():
                shutil.copyfile(suite.manifest_path, saved_manifest)
        return state
    if dry_run:
        return {"identity": suite.identity, "fine_centers": {}, "rows": []}
    if state_path.exists():
        raise ValueError(
            f"existing sweep state found; use --resume: {state_path}")
    if suite.report_dir.exists() and any(suite.report_dir.iterdir()):
        raise ValueError(
            f"report directory is not empty; use a new directory: {suite.report_dir}")
    state = {"identity": suite.identity, "fine_centers": {}, "rows": []}
    suite.report_dir.mkdir(parents=True, exist_ok=True)
    persist_suite(suite, state)
    suite.results_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(suite.manifest_path, suite.report_dir / "manifest.yaml")
    return state


def _fmt_float(value: float) -> str:
    return format(value, ".10g").replace("-", "m").replace(".", "p")


def _tracker_name(suite: SweepSuite, model: ModelSweep,
                  candidate: Candidate) -> str:
    return (
        f"{suite.tracker_prefix}_{model.label}_{model.checkpoint_path.stem}_"
        f"{candidate.candidate_id}_pk{_fmt_float(candidate.penalty_k)}_"
        f"wi{_fmt_float(candidate.window_influence)}_"
        f"lr{_fmt_float(candidate.track_lr)}")


def _write_candidate_config(
        model: ModelSweep, candidate: Candidate, path: Path) -> None:
    config = yaml.safe_load(yaml.safe_dump(model.base_config))
    config["TRACK"]["PENALTY_K"] = candidate.penalty_k
    config["TRACK"]["WINDOW_INFLUENCE"] = candidate.window_influence
    config["TRACK"]["LR"] = candidate.track_lr
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(config, sort_keys=False, allow_unicode=True),
        encoding="utf-8")


def read_metrics(report_path: Path, tracker_name: str) -> tuple[float, float, float]:
    if not report_path.is_file():
        raise ValueError(f"performance report was not created: {report_path}")
    data = json.loads(report_path.read_text(encoding="utf-8"))
    overall = data.get(tracker_name, {}).get("overall")
    if not isinstance(overall, dict):
        raise ValueError(f"report does not contain {tracker_name}.overall")
    try:
        metrics = tuple(float(overall[key]) for key in ("ao", "sr", "speed_fps"))
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("report requires numeric ao, sr, and speed_fps") from error
    if not all(math.isfinite(value) for value in metrics):
        raise ValueError("report metrics must be finite")
    if not 0 <= metrics[0] <= 1 or not 0 <= metrics[1] <= 1 or metrics[2] < 0:
        raise ValueError("report metrics are outside valid bounds")
    return metrics


def run_candidate(
        suite: SweepSuite, model: ModelSweep, candidate: Candidate,
        gpu_id: str, num: int, previous: dict[str, Any] | None = None,
        python: str = sys.executable) -> dict[str, Any]:
    tracker_name = _tracker_name(suite, model, candidate)
    model_dir = suite.report_dir / model.label
    config_path = model_dir / "configs" / f"{candidate.candidate_id}.yaml"
    log_path = model_dir / "logs" / f"{candidate.candidate_id}.log"
    report_path = GOT_REPORTS_ROOT / tracker_name / "performance.json"
    _write_candidate_config(model, candidate, config_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    before_signature = None
    if report_path.is_file():
        before_signature = (report_path.stat().st_mtime_ns, sha256_file(report_path))
    command = [
        python, "bin/test.py",
        "--dataset", suite.dataset,
        "--dataset_root", str(suite.dataset_root),
        "--config", str(config_path),
        "--snapshot", str(model.checkpoint_path),
        "--tracker_name", tracker_name,
        "--save_path", str(suite.results_dir),
        "--tracker_path", str(suite.results_dir),
        "--num", str(num),
    ]
    if gpu_id != "not_set":
        command.extend(("--gpu_id", gpu_id))
    print("RUN:", " ".join(command), flush=True)
    returncode = 127
    execution_error = ""
    try:
        with log_path.open("w", encoding="utf-8") as log:
            process = subprocess.run(
                command, cwd=REPOSITORY_ROOT, stdout=log,
                stderr=subprocess.STDOUT, text=True, check=False)
        returncode = int(process.returncode)
    except (OSError, subprocess.SubprocessError) as error:
        execution_error = str(error)
        log_path.write_text(execution_error + "\n", encoding="utf-8")

    row = {
        "label": model.label,
        "candidate_id": candidate.candidate_id,
        "order": candidate.order,
        "stage": candidate.stage,
        "status": "failed",
        "tracker_name": tracker_name,
        "penalty_k": candidate.penalty_k,
        "window_influence": candidate.window_influence,
        "track_lr": candidate.track_lr,
        "ao": None,
        "sr": None,
        "fps": None,
        "returncode": returncode,
        "attempts": int(previous.get("attempts", 0)) + 1 if previous else 1,
        "checkpoint": str(model.checkpoint_path),
        "config": str(config_path),
        "log": str(log_path),
        "report": str(report_path),
        "error": execution_error,
    }
    if returncode != 0:
        row["error"] = execution_error or f"bin/test.py exited with code {returncode}"
        return row
    try:
        after_signature = None
        if report_path.is_file():
            after_signature = (
                report_path.stat().st_mtime_ns, sha256_file(report_path))
        if before_signature is not None and after_signature == before_signature:
            raise ValueError("performance report was not refreshed")
        row["ao"], row["sr"], row["fps"] = read_metrics(
            report_path, tracker_name)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        row["error"] = str(error)
        return row
    row["status"] = "success"
    row["error"] = ""
    return row


def _replace_row(state: dict[str, Any], row: dict[str, Any]) -> None:
    key = (row["label"], row["candidate_id"])
    state["rows"] = [
        current for current in state["rows"]
        if (current["label"], current["candidate_id"]) != key]
    state["rows"].append(row)


def _candidate_row(
        state: dict[str, Any], label: str, candidate_id: str
        ) -> dict[str, Any] | None:
    return next((row for row in state["rows"]
                 if row["label"] == label
                 and row["candidate_id"] == candidate_id), None)


def _run_or_resume_candidate(
        suite: SweepSuite, model: ModelSweep, candidate: Candidate,
        state: dict[str, Any], rerun_failed: bool, gpu_id: str,
        num: int) -> dict[str, Any]:
    previous = _candidate_row(state, model.label, candidate.candidate_id)
    if previous is not None:
        if previous["status"] == "success":
            print(f"SKIP success: {model.label}/{candidate.candidate_id}", flush=True)
            return previous
        if not rerun_failed:
            print(f"SKIP failed: {model.label}/{candidate.candidate_id}", flush=True)
            return previous
    try:
        row = run_candidate(
            suite, model, candidate, gpu_id, num, previous=previous)
    except Exception as error:
        tracker_name = _tracker_name(suite, model, candidate)
        model_dir = suite.report_dir / model.label
        row = {
            "label": model.label,
            "candidate_id": candidate.candidate_id,
            "order": candidate.order,
            "stage": candidate.stage,
            "status": "failed",
            "tracker_name": tracker_name,
            "penalty_k": candidate.penalty_k,
            "window_influence": candidate.window_influence,
            "track_lr": candidate.track_lr,
            "ao": None,
            "sr": None,
            "fps": None,
            "returncode": 127,
            "attempts": int(previous.get("attempts", 0)) + 1 if previous else 1,
            "checkpoint": str(model.checkpoint_path),
            "config": str(model_dir / "configs" / f"{candidate.candidate_id}.yaml"),
            "log": str(model_dir / "logs" / f"{candidate.candidate_id}.log"),
            "report": str(GOT_REPORTS_ROOT / tracker_name / "performance.json"),
            "error": f"{type(error).__name__}: {error}",
        }
    _replace_row(state, row)
    persist_suite(suite, state)
    print(
        f"{model.label}/{candidate.candidate_id}: {row['status']}",
        flush=True)
    return row


def run_model(
        suite: SweepSuite, model: ModelSweep, state: dict[str, Any],
        rerun_failed: bool, gpu_id: str, num: int) -> None:
    candidates = initial_candidates(model)
    reference = _run_or_resume_candidate(
        suite, model, candidates[0], state, rerun_failed, gpu_id, num)
    if reference["status"] != "success":
        print(
            f"{model.label}: reference failed; skipping the remaining 33 candidates",
            flush=True)
        persist_suite(suite, state)
        return
    for candidate in candidates[1:]:
        _run_or_resume_candidate(
            suite, model, candidate, state, rerun_failed, gpu_id, num)

    center = state["fine_centers"].get(model.label)
    if center is None:
        center_row = best_row(_rows_for_model(state, model.label))
        if center_row is None:
            raise RuntimeError(f"{model.label} has no successful fine-stage center")
        center = {
            key: center_row[key] for key in (
                "candidate_id", "penalty_k", "window_influence", "track_lr")
        }
        state["fine_centers"][model.label] = center
        persist_suite(suite, state)
    for candidate in fine_candidates(model, center):
        _run_or_resume_candidate(
            suite, model, candidate, state, rerun_failed, gpu_id, num)


def _dry_run(suite: SweepSuite, models: list[ModelSweep]) -> None:
    print(
        f"D1 sweep: {len(models)} model(s), 34 candidates each, "
        f"{34 * len(models)} maximum runs",
        flush=True)
    print(f"Dataset: {suite.dataset_root}", flush=True)
    print(f"Artifacts: {suite.report_dir}", flush=True)
    for model in models:
        candidates = initial_candidates(model)
        print(
            f"{model.label}: {model.checkpoint_path} | reference "
            f"{model.reference} | {len(candidates) - 1} coarse | "
            "6 fine around the runtime best",
            flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST)
    parser.add_argument("--only", action="append", default=[])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--rerun-failed", action="store_true")
    parser.add_argument("--gpu-id", default="not_set")
    parser.add_argument("--num", type=int, default=1)
    args = parser.parse_args(argv)
    if args.rerun_failed and not args.resume:
        parser.error("--rerun-failed requires --resume")
    if args.num < 1:
        parser.error("--num must be at least 1")

    try:
        suite = load_manifest(args.manifest)
        available = {model.label for model in suite.models}
        unknown = sorted(set(args.only) - available)
        if unknown:
            raise ValueError("unknown --only labels: {}".format(", ".join(unknown)))
        selected = [
            model for model in suite.models
            if not args.only or model.label in args.only]
        if not selected:
            raise ValueError("no models selected")
        state = _load_or_create_state(
            suite, resume=args.resume, dry_run=args.dry_run)
    except (OSError, ValueError, json.JSONDecodeError, yaml.YAMLError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2

    if args.dry_run:
        _dry_run(suite, selected)
        return 0
    for index, model in enumerate(selected, 1):
        print(
            f"[{index}/{len(selected)}] {model.label}: "
            f"{model.checkpoint_path.name}", flush=True)
        run_model(
            suite, model, state, args.rerun_failed, args.gpu_id, args.num)
    persist_suite(suite, state)
    failed = [
        row for row in state["rows"]
        if row["label"] in {model.label for model in selected}
        and row["status"] != "success"]
    print(f"Summary: {suite.report_dir / 'suite_summary.md'}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
