#!/usr/bin/env python3
"""Visualize NanoTrack-prepared crop511 samples and training boxes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def training_box_on_crop(image_shape: tuple[int, int], source_box_xyxy: list[float], exemplar_size: int) -> np.ndarray:
    height, width = image_shape
    x1, y1, x2, y2 = source_box_xyxy
    box_w = x2 - x1
    box_h = y2 - y1
    context_amount = 0.5
    wc_z = box_w + context_amount * (box_w + box_h)
    hc_z = box_h + context_amount * (box_w + box_h)
    s_z = float(np.sqrt(wc_z * hc_z))
    scale_z = exemplar_size / s_z
    scaled_w = box_w * scale_z
    scaled_h = box_h * scale_z
    cx, cy = width // 2, height // 2
    return np.array(
        [
            cx - (scaled_w - 1) / 2,
            cy - (scaled_h - 1) / 2,
            scaled_w,
            scaled_h,
        ],
        dtype=np.float32,
    )


def draw_box(frame: np.ndarray, box_xywh: np.ndarray, color: tuple[int, int, int], label: str) -> None:
    x, y, w, h = [int(round(v)) for v in box_xywh[:4]]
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


def pick_video(metadata: dict[str, Any], requested: str) -> str:
    if requested:
        if requested not in metadata:
            raise KeyError(f"Video not found in annotation: {requested}")
        return requested
    return sorted(metadata.keys())[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize prepared NanoTrack crop511 data")
    parser.add_argument("--prepared_root", default="prepared_data/GOT-10k", help="Root with crop511/ and train.json")
    parser.add_argument("--anno", default="", help="Annotation JSON override")
    parser.add_argument("--crop_root", default="", help="crop511 root override")
    parser.add_argument("--video", default="", help="Video name; default is first in JSON")
    parser.add_argument("--track", default="00")
    parser.add_argument("--output", default="", help="Output mp4 path")
    parser.add_argument("--fps", type=float, default=25.0)
    parser.add_argument("--max_frames", type=int, default=0, help="0 means all frames")
    parser.add_argument("--sample_dir", default="", help="Optional directory for annotated jpg samples")
    parser.add_argument("--sample_every", type=int, default=25, help="Write one sample every N frames")
    parser.add_argument("--exemplar_size", type=int, default=127)
    args = parser.parse_args()

    prepared_root = Path(args.prepared_root)
    anno_path = Path(args.anno) if args.anno else prepared_root / "train.json"
    crop_root = Path(args.crop_root) if args.crop_root else prepared_root / "crop511"
    metadata = json.loads(anno_path.read_text(encoding="utf-8"))

    video = pick_video(metadata, args.video)
    if args.track not in metadata[video]:
        raise KeyError(f"Track {args.track} not found for {video}")

    frames = sorted(k for k in metadata[video][args.track].keys() if k.isdigit())
    if args.max_frames > 0:
        frames = frames[: args.max_frames]
    if not frames:
        raise RuntimeError("No frames to render")

    first_path = crop_root / video / f"{frames[0]}.{args.track}.x.jpg"
    first = cv2.imread(str(first_path), cv2.IMREAD_COLOR)
    if first is None:
        raise RuntimeError(f"Failed to read {first_path}")

    output = Path(args.output) if args.output else Path("visualizations") / f"prepared_{video}_{args.track}.mp4"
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

    for idx, frame_key in enumerate(frames):
        image_path = crop_root / video / f"{frame_key}.{args.track}.x.jpg"
        frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if frame is None:
            continue

        source_box = metadata[video][args.track][frame_key]
        train_box = training_box_on_crop(frame.shape[:2], source_box, args.exemplar_size)
        draw_box(frame, train_box, (80, 220, 80), "training bbox")
        cv2.drawMarker(
            frame,
            (frame.shape[1] // 2, frame.shape[0] // 2),
            (40, 80, 255),
            cv2.MARKER_CROSS,
            20,
            2,
        )
        cv2.putText(
            frame,
            f"{video} {frame_key} source_xyxy={source_box}",
            (12, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        writer.write(frame)
        if sample_dir is not None and (idx == 0 or (idx + 1) % args.sample_every == 0):
            cv2.imwrite(str(sample_dir / f"{frame_key}.jpg"), frame)

    writer.release()
    print(f"video: {output}")
    if sample_dir is not None:
        print(f"samples: {sample_dir}")


if __name__ == "__main__":
    main()
