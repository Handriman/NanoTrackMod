#!/usr/bin/env python3
"""Write layer-wise Conv/BatchNorm statistics for two NanoTrack checkpoints."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nanotrack.core.config import cfg
from nanotrack.models.model_builder import ModelBuilder


def stats(tensor: torch.Tensor) -> dict[str, float]:
    values = tensor.detach().cpu().double().reshape(-1)
    return {
        "mean": float(values.mean()),
        "std": float(values.std(unbiased=False)),
        "min": float(values.min()),
        "max": float(values.max()),
        "norm": float(values.norm()),
    }


def load_model(path: Path) -> tuple[ModelBuilder, dict]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = checkpoint.get("state_dict", checkpoint)
    state = {key.removeprefix("module."): value for key, value in state.items()}
    model = ModelBuilder().eval()
    model.load_state_dict(state, strict=True)
    return model, {"path": str(path), "epoch": checkpoint.get("epoch"), "tensors": len(state)}


def collect(model: ModelBuilder, label: str) -> tuple[list[dict], list[dict]]:
    conv_rows = []
    bn_rows = []
    for name, module in model.named_modules():
        component = name.split(".", 1)[0]
        if isinstance(module, nn.Conv2d):
            conv_rows.append({
                "checkpoint": label,
                "component": component,
                "layer": name,
                "shape": str(tuple(module.weight.shape)),
                **stats(module.weight),
            })
        elif isinstance(module, nn.BatchNorm2d):
            row = {
                "checkpoint": label,
                "component": component,
                "layer": name,
                "channels": module.num_features,
                "num_batches_tracked": int(module.num_batches_tracked),
            }
            for field, tensor in (
                ("running_mean", module.running_mean),
                ("running_var", module.running_var),
                ("gamma", module.weight),
                ("beta", module.bias),
            ):
                for metric, value in stats(tensor).items():
                    row[f"{field}_{metric}"] = value
            bn_rows.append(row)
    return conv_rows, bn_rows


def paired_summary(left_rows: list[dict], right_rows: list[dict], fields: list[str]) -> dict:
    left = {row["layer"]: row for row in left_rows}
    right = {row["layer"]: row for row in right_rows}
    result = {}
    for component in sorted({row["component"] for row in left_rows}):
        layers = [name for name, row in left.items() if row["component"] == component]
        result[component] = {"layers": len(layers)}
        for field in fields:
            differences = np.asarray([abs(left[name][field] - right[name][field]) for name in layers])
            result[component][field] = {
                "mean_abs_layer_difference": float(differences.mean()),
                "max_abs_layer_difference": float(differences.max()),
                "max_difference_layer": layers[int(differences.argmax())],
            }
    return result


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="models/config/configv3_base.yaml")
    parser.add_argument("--official", default="models/pretrained/nanotrackv3.pth")
    parser.add_argument("--baseline", default="models/snapshot/baseline_e49.pth")
    parser.add_argument("--output-dir", default="reports/checkpoint_audit")
    args = parser.parse_args()

    cfg.merge_from_file(args.config)
    cfg.CUDA = False
    official, official_meta = load_model(Path(args.official))
    baseline, baseline_meta = load_model(Path(args.baseline))
    official_conv, official_bn = collect(official, "official")
    baseline_conv, baseline_bn = collect(baseline, "baseline")

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "conv_stats.csv", official_conv + baseline_conv)
    write_csv(output / "bn_stats.csv", official_bn + baseline_bn)
    report = {
        "official": official_meta,
        "baseline": baseline_meta,
        "counts": {"conv": len(official_conv), "batch_norm": len(official_bn)},
        "conv_comparison": paired_summary(
            official_conv, baseline_conv, ["mean", "std", "min", "max", "norm"]),
        "batch_norm_comparison": paired_summary(
            official_bn, baseline_bn,
            [
                "running_mean_mean", "running_mean_std", "running_mean_norm",
                "running_var_mean", "running_var_std", "running_var_norm",
                "gamma_mean", "gamma_std", "gamma_norm",
                "beta_mean", "beta_std", "beta_norm",
            ],
        ),
    }
    (output / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"report: {output / 'report.json'}")
    print(f"conv layers: {len(official_conv)}, batch norm layers: {len(official_bn)}")


if __name__ == "__main__":
    main()
