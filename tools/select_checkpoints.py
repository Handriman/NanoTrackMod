#!/usr/bin/env python3
"""Select the best tracker checkpoints from one or more training configs.

Each ``--config`` value identifies an experiment.  The script evaluates a
coarse epoch grid, selects the best AO, then evaluates every available epoch
in a small neighbourhood around that candidate.  It deliberately keeps each
configuration's tracker parameters fixed: this is checkpoint selection, not a
tracker-parameter sweep.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
REPORTS_ROOT = REPOSITORY_ROOT / "reports" / "GOT-10k"
CHECKPOINT_PATTERN = re.compile(r"checkpoint_e(\d+)\.pth$")

CSV_FIELDS = [
    "label", "config", "snapshot_dir", "stage", "epoch", "checkpoint",
    "status", "selected", "ao", "sr", "fps", "penalty_k",
    "window_influence", "track_lr", "backbone", "adjust", "head",
    "frame_range", "train_epochs", "fusion_mode", "tracker_name",
    "returncode", "error",
]


@dataclass(frozen=True)
class Experiment:
    """A resolved configuration and the checkpoint directory it uses."""

    label: str
    config_path: Path
    snapshot_dir: Path
    config_hash: str
    config: dict[str, Any]

    @property
    def train_epochs(self) -> int:
        return int(self.config["TRAIN"]["EPOCH"])


def parse_named_path(value: str) -> tuple[str | None, Path]:
    """Parse ``label=path`` while allowing an unlabelled config path."""
    if "=" not in value:
        return None, Path(value)
    label, raw_path = value.split("=", 1)
    if not label or not raw_path:
        raise ValueError("expected label=path, got {!r}".format(value))
    return label, Path(raw_path)


def normalise_label(value: str) -> str:
    label = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_.-")
    if not label:
        raise ValueError("experiment label contains no usable characters")
    return label


def config_label(label: str | None, path: Path) -> str:
    return normalise_label(label or path.stem)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def nested_value(config: dict[str, Any], *keys: str) -> Any:
    current: Any = config
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return None
        current = current[key]
    return current


def experiment_metadata(experiment: Experiment) -> dict[str, Any]:
    config = experiment.config
    return {
        "penalty_k": nested_value(config, "TRACK", "PENALTY_K"),
        "window_influence": nested_value(config, "TRACK", "WINDOW_INFLUENCE"),
        "track_lr": nested_value(config, "TRACK", "LR"),
        "backbone": nested_value(config, "BACKBONE", "TYPE"),
        "adjust": nested_value(config, "ADJUST", "TYPE"),
        "head": nested_value(config, "BAN", "TYPE"),
        "frame_range": (
            nested_value(config, "DATASET", "GOT", "FRAME_RANGE")
            if nested_value(config, "DATASET", "GOT", "FRAME_RANGE") is not None
            else nested_value(config, "DATASET", "GOT10K", "FRAME_RANGE")
        ),
        "train_epochs": experiment.train_epochs,
        "fusion_mode": "learned" if str(nested_value(config, "BAN", "TYPE") or "").startswith("MultiBAN") else "",
    }


def load_experiments(
    config_values: list[str], snapshot_values: list[str],
) -> list[Experiment]:
    overrides: dict[str, Path] = {}
    for raw_value in snapshot_values:
        label, path = parse_named_path(raw_value)
        if label is None:
            raise ValueError("--snapshot-dir must use label=path")
        label = normalise_label(label)
        if label in overrides:
            raise ValueError("duplicate --snapshot-dir label: {}".format(label))
        overrides[label] = path.resolve()

    experiments: list[Experiment] = []
    labels: set[str] = set()
    for raw_value in config_values:
        explicit_label, raw_path = parse_named_path(raw_value)
        path = raw_path.resolve()
        label = config_label(explicit_label, path)
        if label in labels:
            raise ValueError("duplicate --config label: {}".format(label))
        if not path.is_file():
            raise ValueError("config does not exist: {}".format(path))
        with path.open(encoding="utf-8") as source:
            config = yaml.safe_load(source)
        if not isinstance(config, dict):
            raise ValueError("config is not a YAML mapping: {}".format(path))
        snapshot_dir = overrides.pop(label, None)
        if snapshot_dir is None:
            snapshot_dir = nested_value(config, "TRAIN", "SNAPSHOT_DIR")
            if not snapshot_dir:
                raise ValueError("TRAIN.SNAPSHOT_DIR is missing in {}".format(path))
            snapshot_dir = Path(snapshot_dir)
            if not snapshot_dir.is_absolute():
                snapshot_dir = REPOSITORY_ROOT / snapshot_dir
        snapshot_dir = snapshot_dir.resolve()
        train_epochs = nested_value(config, "TRAIN", "EPOCH")
        if not isinstance(train_epochs, int) or train_epochs < 1:
            raise ValueError("TRAIN.EPOCH must be a positive integer in {}".format(path))
        experiments.append(Experiment(
            label=label,
            config_path=path,
            snapshot_dir=snapshot_dir,
            config_hash=sha256(path),
            config=config,
        ))
        labels.add(label)
    if overrides:
        raise ValueError("--snapshot-dir has no matching --config: {}".format(
            ", ".join(sorted(overrides))))
    return experiments


def coarse_epochs(start: int, end: int, step: int) -> list[int]:
    return list(range(start, end + 1, step))


def fine_epochs(start: int, end: int, centre: int, radius: int) -> list[int]:
    return list(range(max(start, centre - radius), min(end, centre + radius) + 1))


def checkpoint_path(snapshot_dir: Path, epoch: int) -> Path:
    return snapshot_dir / "checkpoint_e{}.pth".format(epoch)


def existing_checkpoint_epochs(snapshot_dir: Path) -> set[int]:
    if not snapshot_dir.is_dir():
        return set()
    epochs = set()
    for path in snapshot_dir.iterdir():
        match = CHECKPOINT_PATTERN.fullmatch(path.name)
        if match and path.is_file():
            epochs.add(int(match.group(1)))
    return epochs


def successful_rows(rows: list[dict[str, Any]], label: str,
                    stage: str | None = None) -> list[dict[str, Any]]:
    matched = [
        row for row in rows
        if row["label"] == label and row["status"] == "success" and
        row.get("ao") not in (None, "")
    ]
    if stage is not None:
        matched = [row for row in matched if row["stage"] == stage]
    return matched


def row_ao(row: dict[str, Any]) -> float:
    return float(row["ao"])


def best_row(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not rows:
        return None
    return min(rows, key=lambda row: (-row_ao(row), int(row["epoch"])))


def read_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in CSV_FIELDS})


def upsert_row(rows: list[dict[str, Any]], candidate: dict[str, Any]) -> None:
    key = (candidate["label"], int(candidate["epoch"]))
    for index, row in enumerate(rows):
        if (row["label"], int(row["epoch"])) == key:
            if row["stage"] != candidate["stage"]:
                candidate["stage"] = "+".join(sorted(
                    set(row["stage"].split("+")) | set(candidate["stage"].split("+"))))
            rows[index] = candidate
            return
    rows.append(candidate)


def tracker_name(experiment: Experiment, epoch: int) -> str:
    return "checkpoint_selection_{}_e{}".format(experiment.label, epoch)


def base_row(experiment: Experiment, stage: str, epoch: int) -> dict[str, Any]:
    metadata = experiment_metadata(experiment)
    return {
        "label": experiment.label,
        "config": str(experiment.config_path),
        "snapshot_dir": str(experiment.snapshot_dir),
        "stage": stage,
        "epoch": epoch,
        "checkpoint": str(checkpoint_path(experiment.snapshot_dir, epoch)),
        "status": "",
        "selected": "",
        "ao": "",
        "sr": "",
        "fps": "",
        "tracker_name": tracker_name(experiment, epoch),
        "returncode": "",
        "error": "",
        **metadata,
    }


def read_performance(tracker: str) -> tuple[float, float, float]:
    path = REPORTS_ROOT / tracker / "performance.json"
    if not path.is_file():
        raise FileNotFoundError("performance report was not created: {}".format(path))
    with path.open(encoding="utf-8") as source:
        report = json.load(source)
    overall = report[tracker]["overall"]
    return float(overall["ao"]), float(overall["sr"]), float(overall["speed_fps"])


def candidate_command(args: argparse.Namespace, experiment: Experiment,
                      epoch: int, results_root: Path) -> list[str]:
    return [
        sys.executable, "bin/test.py", "--dataset", args.dataset,
        "--dataset_root", args.dataset_root, "--config", str(experiment.config_path),
        "--snapshot", str(checkpoint_path(experiment.snapshot_dir, epoch)),
        "--tracker_name", tracker_name(experiment, epoch), "--save_path",
        str(results_root), "--tracker_path", str(results_root), "--num", str(args.num),
    ]


def run_candidate(args: argparse.Namespace, experiment: Experiment, stage: str,
                  epoch: int, results_root: Path, logs_root: Path) -> dict[str, Any]:
    row = base_row(experiment, stage, epoch)
    checkpoint = checkpoint_path(experiment.snapshot_dir, epoch)
    if not checkpoint.is_file():
        row.update(status="missing", error="checkpoint does not exist")
        return row
    if args.dry_run:
        row.update(status="planned")
        return row

    command = candidate_command(args, experiment, epoch, results_root)
    print(
        "{} {} e{}: tracking GOT-10k validation (checkpoint: {})".format(
            experiment.label, stage, epoch, checkpoint.name),
        flush=True)
    started = time.monotonic()
    try:
        process = subprocess.Popen(
            command, cwd=REPOSITORY_ROOT, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        while True:
            try:
                output, _ = process.communicate(timeout=30)
                break
            except subprocess.TimeoutExpired:
                elapsed = int(time.monotonic() - started)
                print(
                    "{} {} e{}: still running ({}m {}s)".format(
                        experiment.label, stage, epoch,
                        elapsed // 60, elapsed % 60),
                    flush=True)
    except OSError as error:
        row.update(status="failed", error=str(error))
        return row
    log_path = logs_root / "{}_e{}.log".format(experiment.label, epoch)
    log_path.write_text(output or "", encoding="utf-8")
    row["returncode"] = process.returncode
    if process.returncode != 0:
        row.update(status="failed", error="bin/test.py returned {}".format(process.returncode))
        return row
    try:
        ao, sr, fps = read_performance(row["tracker_name"])
    except (FileNotFoundError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        row.update(status="failed", error=str(error))
        return row
    row.update(status="success", ao=ao, sr=sr, fps=fps)
    elapsed = int(time.monotonic() - started)
    print(
        "{} {} e{}: evaluation complete in {}m {}s".format(
            experiment.label, stage, epoch, elapsed // 60, elapsed % 60),
        flush=True)
    return row


def manifest(args: argparse.Namespace, experiments: list[Experiment]) -> dict[str, Any]:
    return {
        "dataset": args.dataset,
        "dataset_root": str(Path(args.dataset_root).resolve()),
        "protocol": {
            "start_epoch": args.start_epoch,
            "end_epoch": args.end_epoch,
            "coarse_step": args.coarse_step,
            "fine_radius": args.fine_radius,
        },
        "experiments": [
            {
                "label": item.label,
                "config": str(item.config_path),
                "config_sha256": item.config_hash,
                "snapshot_dir": str(item.snapshot_dir),
            }
            for item in experiments
        ],
    }


def write_summary(path: Path, rows: list[dict[str, Any]],
                  experiments: list[Experiment]) -> None:
    selected: dict[str, Any] = {}
    for experiment in experiments:
        selected[experiment.label] = best_row(successful_rows(rows, experiment.label))
    path.write_text(json.dumps({"selected": selected, "rows": rows}, indent=2) + "\n",
                    encoding="utf-8")


def markdown_value(value: Any, digits: int = 4) -> str:
    if value in (None, ""):
        return "—"
    try:
        return "{:.{}f}".format(float(value), digits)
    except (TypeError, ValueError):
        pass
    return str(value)


def write_markdown(path: Path, rows: list[dict[str, Any]],
                   experiments: list[Experiment]) -> None:
    selected = {
        experiment.label: best_row(successful_rows(rows, experiment.label))
        for experiment in experiments
    }
    lines = [
        "# Checkpoint selection", "",
        "## Selected checkpoints", "",
        "| Experiment | Epoch | AO | SR | FPS | Checkpoint |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for experiment in experiments:
        row = selected[experiment.label]
        if row is None:
            lines.append("| {} | — | — | — | — | — |".format(experiment.label))
        else:
            lines.append("| {label} | {epoch} | {ao} | {sr} | {fps} | `{checkpoint}` |".format(
                label=experiment.label, epoch=row["epoch"],
                ao=markdown_value(row["ao"]), sr=markdown_value(row["sr"]),
                fps=markdown_value(row["fps"], 2), checkpoint=row["checkpoint"]))
    for experiment in experiments:
        metadata = experiment_metadata(experiment)
        lines.extend([
            "", "## {}".format(experiment.label), "",
            "Config: `{}`  ".format(experiment.config_path),
            "Checkpoints: `{}`  ".format(experiment.snapshot_dir),
            "Architecture: backbone `{}`, adjust `{}`, head `{}`; FRAME_RANGE `{}`.".format(
                metadata["backbone"], metadata["adjust"], metadata["head"],
                metadata["frame_range"]), "",
            "| Stage | Epoch | Status | AO | SR | FPS | PK | WI | LR | Selected |",
            "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ])
        experiment_rows = sorted(
            (row for row in rows if row["label"] == experiment.label),
            key=lambda row: int(row["epoch"]))
        selected_epoch = None if selected[experiment.label] is None else int(selected[experiment.label]["epoch"])
        for row in experiment_rows:
            marker = "yes" if int(row["epoch"]) == selected_epoch else ""
            lines.append(
                "| {stage} | {epoch} | {status} | {ao} | {sr} | {fps} | {pk} | {wi} | {lr} | {marker} |".format(
                    stage=row["stage"], epoch=row["epoch"], status=row["status"],
                    ao=markdown_value(row["ao"]), sr=markdown_value(row["sr"]),
                    fps=markdown_value(row["fps"], 2),
                    pk=markdown_value(row["penalty_k"]),
                    wi=markdown_value(row["window_influence"]),
                    lr=markdown_value(row["track_lr"]), marker=marker))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def persist(output_dir: Path, rows: list[dict[str, Any]],
            experiments: list[Experiment]) -> None:
    write_rows(output_dir / "epoch_evaluations.csv", rows)
    write_summary(output_dir / "summary.json", rows, experiments)
    write_markdown(output_dir / "checkpoint_selection.md", rows, experiments)


def should_reuse(rows: list[dict[str, Any]], label: str, epoch: int,
                 rerun_failed: bool) -> bool:
    for row in rows:
        if row["label"] != label or int(row["epoch"]) != epoch:
            continue
        if row["status"] == "success":
            return True
        if row["status"] == "failed" and not rerun_failed:
            return True
    return False


def evaluate_epochs(args: argparse.Namespace, experiment: Experiment,
                    stage: str, epochs: list[int], rows: list[dict[str, Any]],
                    output_dir: Path, results_root: Path, logs_root: Path,
                    experiments: list[Experiment]) -> None:
    for epoch in epochs:
        if should_reuse(rows, experiment.label, epoch, args.rerun_failed):
            continue
        row = run_candidate(args, experiment, stage, epoch, results_root, logs_root)
        upsert_row(rows, row)
        persist(output_dir, rows, experiments)
        print("{} e{}: {}{}".format(
            experiment.label, epoch, row["status"],
            " AO={:.6f}".format(float(row["ao"])) if row["ao"] not in (None, "") else ""),
            flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", action="append", required=True,
                        help="repeatable [label=]path.yaml")
    parser.add_argument("--snapshot-dir", action="append", default=[],
                        help="repeatable label=directory override")
    parser.add_argument("--dataset", default="GOT-10k")
    parser.add_argument("--dataset-root", default="my_got10k")
    parser.add_argument("--output-dir", default="reports/checkpoint_selection")
    parser.add_argument("--num", type=int, default=1)
    parser.add_argument("--start-epoch", type=int, default=20)
    parser.add_argument("--end-epoch", type=int, default=0,
                        help="0 uses TRAIN.EPOCH separately for each config")
    parser.add_argument("--coarse-step", type=int, default=5)
    parser.add_argument("--fine-radius", type=int, default=5)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--rerun-failed", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.num < 1 or args.start_epoch < 1 or args.end_epoch < 0 or \
            args.coarse_step < 1 or args.fine_radius < 0:
        parser.error("epoch values and --num must be positive (or --end-epoch 0)")
    return args


def main() -> int:
    args = parse_args()
    try:
        experiments = load_experiments(args.config, args.snapshot_dir)
    except ValueError as error:
        raise SystemExit("configuration error: {}".format(error))

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    logs_root = output_dir / "logs"
    results_root = output_dir / "results"
    logs_root.mkdir(exist_ok=True)
    current_manifest = manifest(args, experiments)
    manifest_path = output_dir / "run_manifest.json"
    rows_path = output_dir / "epoch_evaluations.csv"
    if manifest_path.exists():
        if not args.resume:
            raise SystemExit("output directory already has a manifest; use --resume or a new --output-dir")
        previous_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous_manifest != current_manifest:
            raise SystemExit("--resume manifest does not match the current inputs")
    elif rows_path.exists():
        raise SystemExit("output directory has rows but no manifest; choose a new --output-dir")
    manifest_path.write_text(json.dumps(current_manifest, indent=2) + "\n", encoding="utf-8")
    rows = read_rows(rows_path) if args.resume else []

    for experiment in experiments:
        end_epoch = args.end_epoch or experiment.train_epochs
        if end_epoch < args.start_epoch:
            print("{}: end epoch {} is before start epoch {}; skipped".format(
                experiment.label, end_epoch, args.start_epoch), flush=True)
            continue
        coarse = coarse_epochs(args.start_epoch, end_epoch, args.coarse_step)
        evaluate_epochs(args, experiment, "coarse", coarse, rows, output_dir,
                        results_root, logs_root, experiments)
        coarse_best = best_row(successful_rows(rows, experiment.label, "coarse"))
        if coarse_best is None:
            print("{}: no successful coarse result; fine stage skipped".format(
                experiment.label), flush=True)
            continue
        fine = fine_epochs(args.start_epoch, end_epoch, int(coarse_best["epoch"]),
                           args.fine_radius)
        evaluate_epochs(args, experiment, "fine", fine, rows, output_dir,
                        results_root, logs_root, experiments)

    for row in rows:
        row["selected"] = ""
    for experiment in experiments:
        selected = best_row(successful_rows(rows, experiment.label))
        if selected is not None:
            selected["selected"] = "yes"
    persist(output_dir, rows, experiments)
    failed = [row for row in rows if row["status"] == "failed"]
    print("report: {}".format(output_dir / "checkpoint_selection.md"))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
