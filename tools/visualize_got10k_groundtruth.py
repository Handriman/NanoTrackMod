#!/usr/bin/env python3
"""Render raw GOT-10k ground-truth boxes on original frames."""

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
        (x, max(20, y - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        color,
        2,
        cv2.LINE_AA,
    )


def resolve_video_dir(dataset_root: Path, subset: str, video: str) -> Path:
    video_dir = dataset_root / subset / video
    if video_dir.is_dir():
        return video_dir

    candidates = sorted((dataset_root / subset).glob(video))
    if candidates and candidates[0].is_dir():
        return candidates[0]

    raise FileNotFoundError(f"Video directory not found: {video_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize raw GOT-10k groundtruth")
    parser.add_argument("--dataset_root", default="my_got10k", help="GOT-10k root")
    parser.add_argument("--subset", default="train", choices=["train", "val", "test"])
    parser.add_argument("--video", required=True, help="Video name, e.g. GOT-10k_Train_000001")
    parser.add_argument("--output", default="", help="Output mp4 path")
    parser.add_argument("--fps", type=float, default=25.0)
    parser.add_argument("--max_frames", type=int, default=0, help="0 means all frames")
    parser.add_argument("--sample_dir", default="", help="Optional directory for annotated jpg samples")
    parser.add_argument("--sample_every", type=int, default=25, help="Write one sample every N frames")
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)
    video_dir = resolve_video_dir(dataset_root, args.subset, args.video)
    gt_path = video_dir / "groundtruth.txt"
    if not gt_path.is_file():
        raise FileNotFoundError(f"Ground truth not found: {gt_path}")

    frame_paths = sorted(video_dir.glob("*.jpg"))
    boxes = load_boxes(gt_path)
    count = min(len(frame_paths), len(boxes))
    if args.max_frames > 0:
        count = min(count, args.max_frames)
    if count <= 0:
        raise RuntimeError("No frames to render")

    first = cv2.imread(str(frame_paths[0]), cv2.IMREAD_COLOR)
    if first is None:
        raise RuntimeError(f"Failed to read {frame_paths[0]}")

    output = Path(args.output) if args.output else Path("visualizations") / f"gt_{args.subset}_{args.video}.mp4"
    output.parent.mkdir(parents=True, exist_ok=True)
    sample_dir = Path(args.sample_dir) if args.sample_dir else None
    if sample_dir is not None:
        sample_dir.mkdir(parents=True, exist_ok=True)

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
        draw_box(frame, boxes[idx], (80, 220, 80), "GT raw x,y,w,h")
        cv2.putText(
            frame,
            f"{args.subset}/{args.video}  frame {idx + 1}/{count}  box {boxes[idx].tolist()}",
            (12, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        writer.write(frame)
        if sample_dir is not None and (idx == 0 or (idx + 1) % args.sample_every == 0):
            cv2.imwrite(str(sample_dir / f"{idx + 1:06d}.jpg"), frame)

    writer.release()
    print(f"video: {output}")
    if sample_dir is not None:
        print(f"samples: {sample_dir}")


if __name__ == "__main__":
    main()
