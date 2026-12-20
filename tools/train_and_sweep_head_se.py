#!/usr/bin/env python3
import argparse
import csv
import itertools
import json
import re
import subprocess
import sys
from pathlib import Path

import yaml


def parse_float_list(value):
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def set_nested(cfg, path, value):
    cur = cfg
    for key in path[:-1]:
        cur = cur[key]
    cur[path[-1]] = value


def fmt_float(value):
    return f"{value:.3f}".replace(".", "p")


def axis_neighbors(best, axis, step):
    center = (best["penalty_k"], best["window_influence"], best["track_lr"])
    candidates = []
    for direction in (-1.0, 1.0):
        point = list(center)
        point[axis] += direction * step
        if point[0] <= 0 or not 0 <= point[1] <= 1 or point[2] <= 0:
            continue
        candidates.append(tuple(round(value, 10) for value in point))
    return candidates


def run_logged(cmd, log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("\nRUN:", " ".join(cmd))
    print("LOG:", log_path)

    with open(log_path, "w", encoding="utf-8") as log_file:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        for line in proc.stdout:
            print(line, end="")
            log_file.write(line)
            log_file.flush()

        return proc.wait()


def load_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def write_yaml(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)


def latest_checkpoint(snapshot_dir):
    snapshot_dir = Path(snapshot_dir)
    best_epoch = None
    best_path = None
    for path in snapshot_dir.glob("checkpoint_e*.pth"):
        match = re.search(r"checkpoint_e(\d+)\.pth$", path.name)
        if not match:
            continue
        epoch = int(match.group(1))
        if best_epoch is None or epoch > best_epoch:
            best_epoch = epoch
            best_path = path
    return best_path, best_epoch


def read_got_report(report_path, tracker_name):
    if not report_path.exists():
        return None, None, None

    with open(report_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    overall = data.get(tracker_name, {}).get("overall", {})
    return (
        overall.get("ao"),
        overall.get("sr"),
        overall.get("speed_fps"),
    )


def write_rows(csv_path, rows):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "rank",
        "tracker_name",
        "checkpoint",
        "epoch",
        "stage",
        "penalty_k",
        "window_influence",
        "track_lr",
        "ao",
        "sr",
        "speed_fps",
        "returncode",
        "config",
        "log",
        "report",
    ]
    sorted_rows = sorted(
        rows,
        key=lambda row: -1.0 if row["ao"] is None else row["ao"],
        reverse=True,
    )
    for idx, row in enumerate(sorted_rows, 1):
        row["rank"] = idx if row["ao"] is not None else ""

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(sorted_rows)


def main():
    parser = argparse.ArgumentParser(
        description="Train DepthwiseBANSE and run GOT-10k tracker-param sweep."
    )
    parser.add_argument(
        "--config",
        default="./models/config/configv3_got10k_local_head_se.yaml",
        help="Training/base sweep config.",
    )
    parser.add_argument("--dataset", default="GOT-10k")
    parser.add_argument("--dataset-root", default="my_got10k")
    parser.add_argument("--snapshot-dir", default="")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--tracker-prefix", default="nanotrack_head_se")
    parser.add_argument("--run-dir", default="reports/head_se_overnight")
    parser.add_argument("--save-path", default="./results")
    parser.add_argument("--tracker-path", default="./results")
    parser.add_argument("--num", default="1")
    parser.add_argument("--gpu-id", default="not_set")
    parser.add_argument("--seed", default="123456")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-sweep", action="store_true")
    parser.add_argument(
        "--sweep-mode", choices=("two-stage", "grid"), default="two-stage",
        help="Two-stage runs a coarse grid followed by local axis neighbors.",
    )
    parser.add_argument(
        "--allow-existing-snapshot",
        action="store_true",
        help="Allow training into a snapshot dir that already has checkpoints.",
    )
    parser.add_argument("--penalty-k", default="0.04,0.10,0.16")
    parser.add_argument("--window-influence", default="0.30,0.50")
    parser.add_argument("--lr", default="0.35,0.45")
    parser.add_argument("--fine-penalty-step", type=float, default=0.03)
    parser.add_argument("--fine-window-step", type=float, default=0.05)
    parser.add_argument("--fine-lr-step", type=float, default=0.05)
    args = parser.parse_args()

    config_path = Path(args.config)
    base_cfg = load_yaml(config_path)
    snapshot_dir = Path(
        args.snapshot_dir or base_cfg["TRAIN"]["SNAPSHOT_DIR"]
    )
    run_dir = Path(args.run_dir)
    logs_dir = run_dir / "logs"
    configs_dir = run_dir / "configs"
    csv_path = run_dir / "sweep_results.csv"
    training_csv_path = run_dir / "train_logs" / "training_metrics.csv"
    summary_path = run_dir / "summary.json"

    run_dir.mkdir(parents=True, exist_ok=True)

    train_cfg = yaml.safe_load(yaml.safe_dump(base_cfg))
    set_nested(train_cfg, ["TRAIN", "LOG_DIR"], str(run_dir / "train_logs"))
    if args.snapshot_dir:
        set_nested(train_cfg, ["TRAIN", "SNAPSHOT_DIR"], str(snapshot_dir))
    train_config_path = run_dir / "train_config.yaml"
    write_yaml(train_config_path, train_cfg)
    base_cfg = train_cfg

    if not args.skip_train:
        existing_checkpoint, _ = latest_checkpoint(snapshot_dir)
        if existing_checkpoint and not args.allow_existing_snapshot:
            raise SystemExit(
                "Snapshot dir already contains checkpoints: "
                f"{snapshot_dir}\n"
                "Use --snapshot-dir for a fresh run or pass "
                "--allow-existing-snapshot if overwriting/continuing is intended."
            )

        train_cmd = [
            args.python,
            "bin/train.py",
            "--cfg",
            str(train_config_path),
            "--seed",
            str(args.seed),
        ]
        train_code = run_logged(train_cmd, logs_dir / "train.log")
        if train_code != 0:
            raise SystemExit(f"Training failed with return code {train_code}")

    if args.checkpoint:
        checkpoint = Path(args.checkpoint)
        epoch = None
        match = re.search(r"checkpoint_e(\d+)\.pth$", checkpoint.name)
        if match:
            epoch = int(match.group(1))
    else:
        checkpoint, epoch = latest_checkpoint(snapshot_dir)
        if checkpoint is None:
            raise SystemExit(f"No checkpoint_e*.pth found in {snapshot_dir}")

    if args.skip_sweep:
        print(f"Selected checkpoint: {checkpoint}")
        return

    penalty_values = parse_float_list(args.penalty_k)
    window_values = parse_float_list(args.window_influence)
    lr_values = parse_float_list(args.lr)

    rows = []
    coarse_combinations = list(itertools.product(
        penalty_values, window_values, lr_values))
    expected_fine = 6 if args.sweep_mode == "two-stage" else 0
    expected_total = len(coarse_combinations) + expected_fine
    print(f"Selected checkpoint: {checkpoint}")
    print(f"Coarse sweep combinations: {len(coarse_combinations)}")
    if args.sweep_mode == "two-stage":
        print(f"Fine sweep combinations: up to {expected_fine}")

    def run_combination(stage, penalty_k, window_influence, track_lr):
        cfg = yaml.safe_load(yaml.safe_dump(base_cfg))
        set_nested(cfg, ["TRACK", "PENALTY_K"], penalty_k)
        set_nested(cfg, ["TRACK", "WINDOW_INFLUENCE"], window_influence)
        set_nested(cfg, ["TRACK", "LR"], track_lr)

        epoch_label = f"e{epoch}" if epoch is not None else checkpoint.stem
        tracker_name = (
            f"{args.tracker_prefix}_{epoch_label}_{stage}"
            f"_pk{fmt_float(penalty_k)}"
            f"_wi{fmt_float(window_influence)}"
            f"_lr{fmt_float(track_lr)}"
        )
        sweep_config = configs_dir / f"{tracker_name}.yaml"
        log_path = logs_dir / f"{tracker_name}.log"
        report_path = Path("reports") / args.dataset / tracker_name / "performance.json"

        write_yaml(sweep_config, cfg)

        test_cmd = [
            args.python,
            "bin/test.py",
            "--dataset",
            args.dataset,
            "--dataset_root",
            args.dataset_root,
            "--config",
            str(sweep_config),
            "--snapshot",
            str(checkpoint),
            "--tracker_name",
            tracker_name,
            "--save_path",
            args.save_path,
            "--tracker_path",
            args.tracker_path,
            "--num",
            str(args.num),
        ]
        if args.gpu_id != "not_set":
            test_cmd.extend(["--gpu_id", args.gpu_id])

        print(f"\n[{len(rows) + 1}/{expected_total}] {tracker_name}")
        returncode = run_logged(test_cmd, log_path)
        ao, sr, speed = read_got_report(report_path, tracker_name)

        row = {
            "rank": "",
            "tracker_name": tracker_name,
            "checkpoint": str(checkpoint),
            "epoch": epoch if epoch is not None else "",
            "stage": stage,
            "penalty_k": penalty_k,
            "window_influence": window_influence,
            "track_lr": track_lr,
            "ao": ao,
            "sr": sr,
            "speed_fps": speed,
            "returncode": returncode,
            "config": str(sweep_config),
            "log": str(log_path),
            "report": str(report_path),
        }
        rows.append(row)
        write_rows(csv_path, rows)

        print(
            "RESULT "
            f"ao={ao} sr={sr} speed_fps={speed} returncode={returncode}"
        )
        return row

    tested = set()
    for combination in coarse_combinations:
        tested.add(tuple(round(value, 10) for value in combination))
        run_combination("coarse", *combination)

    coarse_valid = [
        row for row in rows
        if row["stage"] == "coarse" and row["ao"] is not None
    ]
    coarse_best = max(coarse_valid, key=lambda row: row["ao"]) \
        if coarse_valid else None

    if args.sweep_mode == "two-stage" and coarse_best is not None:
        for axis, step in enumerate((
            args.fine_penalty_step,
            args.fine_window_step,
            args.fine_lr_step,
        )):
            current_valid = [row for row in rows if row["ao"] is not None]
            current_best = max(current_valid, key=lambda row: row["ao"])
            for combination in axis_neighbors(current_best, axis, step):
                if combination in tested:
                    continue
                tested.add(combination)
                run_combination("fine", *combination)

    valid_rows = [row for row in rows if row["ao"] is not None]
    best = max(valid_rows, key=lambda row: row["ao"]) if valid_rows else None
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "config": str(train_config_path),
                "checkpoint": str(checkpoint),
                "epoch": epoch,
                "sweep_mode": args.sweep_mode,
                "coarse_combinations": len(coarse_combinations),
                "fine_combinations": sum(
                    row["stage"] == "fine" for row in rows),
                "total_combinations": len(rows),
                "coarse_best": coarse_best,
                "best": best,
                "csv": str(csv_path),
                "training_csv": str(training_csv_path),
            },
            f,
            indent=2,
        )

    print(f"\nSaved CSV: {csv_path}")
    print(f"Training CSV: {training_csv_path}")
    print(f"Saved summary: {summary_path}")
    if best:
        print("BEST BY AO:")
        print(best)


if __name__ == "__main__":
    main()
