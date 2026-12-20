#!/usr/bin/env python3
"""Render GOT-10k tracking results as an annotated video."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def load_boxes(path: Path) -> np.ndarray:
    boxes = np.loadtxt(str(path), delimiter=",", dtype=np.float32)
    if boxes.ndim == 1:
        boxes = boxes.reshape(1, 4)
    return boxes


def draw_box(frame: np.ndarray, box: np.ndarray, color: tuple[int, int, int], label: str) -> None:
    x, y, w, h = [int(round(v)) for v in box[:4]]
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    cv2.putText(
        frame,
        label,
        (x, max(18, y - 6)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2,
        cv2.LINE_AA,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize GOT-10k predictions over frames")
    parser.add_argument("--dataset_root", default="my_got10k", help="GOT-10k root with val/")
    parser.add_argument("--tracker_name", required=True, help="Tracker result folder name")
    parser.add_argument("--video", required=True, help="GOT-10k val video name")
    parser.add_argument("--results_root", default="results/GOT-10k", help="GOT-10k results root")
    parser.add_argument("--output", default="", help="Output mp4 path")
    parser.add_argument("--fps", type=float, default=25.0)
    parser.add_argument("--max_frames", type=int, default=0, help="0 means all frames")
    args = parser.parse_args()

    video_dir = Path(args.dataset_root) / "val" / args.video
    gt_path = video_dir / "groundtruth.txt"
    pred_path = Path(args.results_root) / args.tracker_name / args.video / f"{args.video}_001.txt"

    if not video_dir.is_dir():
        raise FileNotFoundError(f"Video directory not found: {video_dir}")
    if not gt_path.is_file():
        raise FileNotFoundError(f"Ground truth not found: {gt_path}")
    if not pred_path.is_file():
        raise FileNotFoundError(f"Prediction not found: {pred_path}")

    frame_paths = sorted(video_dir.glob("*.jpg"))
    gt_boxes = load_boxes(gt_path)
    pred_boxes = load_boxes(pred_path)
    count = min(len(frame_paths), len(gt_boxes), len(pred_boxes))
    if args.max_frames > 0:
        count = min(count, args.max_frames)
    if count <= 0:
        raise RuntimeError("No frames to render")

    first = cv2.imread(str(frame_paths[0]), cv2.IMREAD_COLOR)
    if first is None:
        raise RuntimeError(f"Failed to read {frame_paths[0]}")

    output = Path(args.output) if args.output else Path("visualizations") / f"{args.tracker_name}_{args.video}.mp4"
    output.parent.mkdir(parents=True, exist_ok=True)

    height, width = first.shape[:2]
    writer = cv2.VideoWriter(
        str(output),
        cv2.VideoWriter_fourcc(*"mp4v"),
        args.fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open video writer: {output}")

    for idx in range(count):
        frame = cv2.imread(str(frame_paths[idx]), cv2.IMREAD_COLOR)
        if frame is None:
            continue
        draw_box(frame, gt_boxes[idx], (80, 220, 80), "GT")
        draw_box(frame, pred_boxes[idx], (40, 80, 255), "PRED")
        cv2.putText(
            frame,
            f"{args.video}  frame {idx + 1}/{count}",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        writer.write(frame)

    writer.release()
    print(f"saved: {output}")


if __name__ == "__main__":
    main()
