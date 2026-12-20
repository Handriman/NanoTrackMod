#!/usr/bin/env python3
"""Evaluate several NanoTrack checkpoints on one fixed GOT-10k val subset."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nanotrack.core.config import cfg
from nanotrack.models.model_builder import ModelBuilder
from nanotrack.tracker.tracker_builder import build_tracker
from nanotrack.utils.bbox import get_axis_aligned_bbox
from toolkit.datasets import DatasetFactory


def load_model(path: Path, device: torch.device) -> tuple[ModelBuilder, int | None]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = checkpoint.get("state_dict", checkpoint)
    state = {key.removeprefix("module."): value for key, value in state.items()}
    model = ModelBuilder().to(device).eval()
    model.load_state_dict(state, strict=True)
    return model, checkpoint.get("epoch") if isinstance(checkpoint, dict) else None


def replace_backbone_batch_norm(
    baseline: ModelBuilder,
    official: ModelBuilder,
    include_affine: bool,
) -> None:
    official_modules = dict(official.backbone.named_modules())
    for name, module in baseline.backbone.named_modules():
        if not isinstance(module, torch.nn.BatchNorm2d):
            continue
        source = official_modules[name]
        module.running_mean.copy_(source.running_mean)
        module.running_var.copy_(source.running_var)
        module.num_batches_tracked.copy_(source.num_batches_tracked)
        if include_affine:
            module.weight.data.copy_(source.weight.data)
            module.bias.data.copy_(source.bias.data)


def rectangle_iou(left: list[float], right: np.ndarray) -> float:
    lx, ly, lw, lh = left
    rx, ry, rw, rh = [float(value) for value in right]
    x1 = max(lx, rx)
    y1 = max(ly, ry)
    x2 = min(lx + lw, rx + rw)
    y2 = min(ly + lh, ry + rh)
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = max(lw, 0.0) * max(lh, 0.0) + max(rw, 0.0) * max(rh, 0.0) - intersection
    return intersection / union if union > 0 else 0.0


def evaluate(model: ModelBuilder, videos: list) -> dict:
    tracker = build_tracker(model)
    sequence_results = {}
    all_ious = []
    started = time.time()
    for video in videos:
        ious = []
        for index, (image, gt_bbox) in enumerate(video):
            if index == 0:
                cx, cy, width, height = get_axis_aligned_bbox(np.asarray(gt_bbox))
                prediction = [cx - (width - 1) / 2, cy - (height - 1) / 2, width, height]
                tracker.init(image, prediction)
            else:
                prediction = tracker.track(image)["bbox"]
            ious.append(rectangle_iou(prediction, np.asarray(gt_bbox)))
        sequence_results[video.name] = {
            "frames": len(ious),
            "ao": float(np.mean(ious)),
            "sr_0_5": float(np.mean(np.asarray(ious) > 0.5)),
        }
        all_ious.extend(ious)
    elapsed = time.time() - started
    return {
        "frames": len(all_ious),
        "ao": float(np.mean(all_ious)),
        "sr_0_5": float(np.mean(np.asarray(all_ious) > 0.5)),
        "elapsed_seconds": elapsed,
        "fps": len(all_ious) / elapsed,
        "sequences": sequence_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="models/config/configv3_base.yaml")
    parser.add_argument("--dataset-root", default="my_got10k")
    parser.add_argument("--max-videos", type=int, default=10)
    parser.add_argument("--output", default="reports/checkpoint_audit/subset_evaluation.json")
    parser.add_argument("--bn-ablation", action="store_true")
    parser.add_argument("checkpoints", nargs="*", default=[
        "models/snapshot/checkpoint_e20.pth",
        "models/snapshot/checkpoint_e30.pth",
        "models/snapshot/checkpoint_e35.pth",
        "models/snapshot/checkpoint_e40.pth",
        "models/snapshot/baseline_e49.pth",
        "models/pretrained/nanotrackv3.pth",
    ])
    args = parser.parse_args()

    cfg.merge_from_file(args.config)
    cfg.CUDA = cfg.CUDA and torch.cuda.is_available()
    device = torch.device("cuda" if cfg.CUDA else "cpu")
    torch.set_num_threads(1)
    dataset = DatasetFactory.create_dataset(
        name="GOT-10k", dataset_root=args.dataset_root, load_img=False)
    videos = [dataset[index] for index in range(min(args.max_videos, len(dataset)))]
    report = {
        "config": args.config,
        "device": str(device),
        "videos": [video.name for video in videos],
        "tracker": {
            "penalty_k": cfg.TRACK.PENALTY_K,
            "window_influence": cfg.TRACK.WINDOW_INFLUENCE,
            "lr": cfg.TRACK.LR,
        },
        "results": {},
    }
    for checkpoint_path in args.checkpoints:
        path = Path(checkpoint_path)
        model, epoch = load_model(path, device)
        print(f"evaluating {path} on {len(videos)} videos ({device})", flush=True)
        result = evaluate(model, videos)
        result["epoch"] = epoch
        report["results"][path.name] = result
        print(
            f"  AO={result['ao']:.6f} SR={result['sr_0_5']:.6f} "
            f"frames={result['frames']} fps={result['fps']:.2f}", flush=True)
        del model

    if args.bn_ablation:
        baseline_path = next(Path(item) for item in args.checkpoints if Path(item).name == "baseline_e49.pth")
        official_path = next(Path(item) for item in args.checkpoints if Path(item).name == "nanotrackv3.pth")
        for include_affine, suffix in ((False, "buffers"), (True, "all")):
            baseline, epoch = load_model(baseline_path, device)
            official, _ = load_model(official_path, device)
            replace_backbone_batch_norm(baseline, official, include_affine)
            key = f"baseline_e49_official_backbone_bn_{suffix}"
            print(f"evaluating {key} on {len(videos)} videos ({device})", flush=True)
            result = evaluate(baseline, videos)
            result["epoch"] = epoch
            report["results"][key] = result
            print(
                f"  AO={result['ao']:.6f} SR={result['sr_0_5']:.6f} "
                f"frames={result['frames']} fps={result['fps']:.2f}", flush=True)
            del baseline, official

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"report: {output}")


if __name__ == "__main__":
    main()
