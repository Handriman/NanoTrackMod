#!/usr/bin/env python3
"""Prepare raw GOT-10k data for NanoTrack training.

The NanoTrack training loader expects SiamFC-style crops:

    data/GOT-10k/crop511/<video>/<frame>.<track>.x.jpg
    data/GOT-10k/train.json

Raw GOT-10k stores frames as 00000001.jpg and boxes in groundtruth.txt as
x,y,w,h. This script crops each frame around the target and writes the JSON
metadata expected by nanotrack.datasets.dataset.SubDataset.
"""

from __future__ import annotations

import argparse
import json
import os
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from tqdm import tqdm


def crop_hwc(image: np.ndarray, bbox: np.ndarray, out_size: int, padding: tuple[float, float, float]) -> np.ndarray:
    x1, y1, x2, y2 = bbox
    crop_width = x2 - x1
    crop_height = y2 - y1

    a = (out_size - 1) / crop_width
    b = (out_size - 1) / crop_height
    c = -a * x1
    d = -b * y1

    mapping = np.array([[a, 0, c], [0, b, d]], dtype=np.float32)
    return cv2.warpAffine(
        image,
        mapping,
        (out_size, out_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=padding,
    )


def crop_like_siamfc(
    image: np.ndarray,
    bbox_xywh: np.ndarray,
    out_size: int,
    exemplar_size: int,
    context_amount: float,
) -> np.ndarray:
    x, y, w, h = bbox_xywh
    target_center = np.array([x + (w - 1) / 2, y + (h - 1) / 2])
    wc_z = w + context_amount * (w + h)
    hc_z = h + context_amount * (w + h)
    s_z = float(np.sqrt(wc_z * hc_z))
    s_x = s_z * out_size / exemplar_size

    crop_bbox = np.array(
        [
            target_center[0] - (s_x - 1) / 2,
            target_center[1] - (s_x - 1) / 2,
            target_center[0] + (s_x - 1) / 2,
            target_center[1] + (s_x - 1) / 2,
        ],
        dtype=np.float32,
    )
    padding = tuple(float(v) for v in image.mean(axis=(0, 1)))
    return crop_hwc(image, crop_bbox, out_size, padding)


def load_groundtruth(path: Path) -> np.ndarray:
    gt = np.loadtxt(str(path), delimiter=",", dtype=np.float32)
    if gt.ndim == 1:
        gt = gt.reshape(1, 4)
    return gt


def process_video(args: tuple[str, str, str, int, int, float, int, bool]) -> tuple[str, dict[str, Any], list[str]]:
    video_name, src_dir, dst_dir, out_size, exemplar_size, context_amount, jpeg_quality, overwrite = args
    src_video_dir = Path(src_dir) / video_name
    dst_video_dir = Path(dst_dir) / video_name
    dst_video_dir.mkdir(parents=True, exist_ok=True)

    warnings: list[str] = []
    gt_path = src_video_dir / "groundtruth.txt"
    if not gt_path.is_file():
        return video_name, {}, [f"{video_name}: missing groundtruth.txt"]

    boxes = load_groundtruth(gt_path)
    image_paths = sorted(src_video_dir.glob("*.jpg"))
    usable = min(len(image_paths), len(boxes))
    if usable == 0:
        return video_name, {}, [f"{video_name}: no usable frames"]
    if len(image_paths) != len(boxes):
        warnings.append(f"{video_name}: {len(image_paths)} images, {len(boxes)} boxes; using {usable}")

    track_data: dict[str, Any] = {"00": {}}
    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]

    for idx in range(usable):
        frame_key = f"{idx + 1:06d}"
        bbox = boxes[idx]
        x, y, w, h = (float(v) for v in bbox)
        if w <= 0 or h <= 0:
            continue

        out_path = dst_video_dir / f"{frame_key}.00.x.jpg"
        if overwrite or not out_path.exists():
            image = cv2.imread(str(image_paths[idx]), cv2.IMREAD_COLOR)
            if image is None:
                warnings.append(f"{video_name}: failed to read {image_paths[idx].name}")
                continue
            crop = crop_like_siamfc(image, bbox, out_size, exemplar_size, context_amount)
            ok = cv2.imwrite(str(out_path), crop, encode_params)
            if not ok:
                warnings.append(f"{video_name}: failed to write {out_path}")
                continue

        track_data["00"][frame_key] = [x, y, x + w, y + h]

    if not track_data["00"]:
        return video_name, {}, warnings + [f"{video_name}: no valid boxes"]
    return video_name, track_data, warnings


def read_video_list(src_root: Path, subset: str) -> list[str]:
    list_path = src_root / subset / "list.txt"
    if list_path.is_file():
        return [line.strip() for line in list_path.read_text().splitlines() if line.strip()]
    return sorted(path.name for path in (src_root / subset).iterdir() if path.is_dir())


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare GOT-10k crop511 data for NanoTrack")
    parser.add_argument("--src", default="my_got10k", help="Raw GOT-10k root with train/val/test")
    parser.add_argument("--dst", default="data/GOT-10k", help="NanoTrack GOT output root")
    parser.add_argument("--subset", default="train", choices=["train", "val"], help="Raw subset to convert")
    parser.add_argument("--max-videos", type=int, default=0, help="Convert only the first N videos; 0 means all")
    parser.add_argument("--num-workers", type=int, default=max(os.cpu_count() or 1, 1))
    parser.add_argument("--out-size", type=int, default=511)
    parser.add_argument("--exemplar-size", type=int, default=127)
    parser.add_argument("--context-amount", type=float, default=0.5)
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument("--overwrite", action="store_true", help="Rewrite existing crop images")
    args = parser.parse_args()

    src_root = Path(args.src)
    dst_root = Path(args.dst)
    src_subset_dir = src_root / args.subset
    crop_root = dst_root / "crop511"
    anno_path = dst_root / f"{args.subset}.json"

    if not src_subset_dir.is_dir():
        raise FileNotFoundError(f"Raw subset directory not found: {src_subset_dir}")

    videos = read_video_list(src_root, args.subset)
    if args.max_videos > 0:
        videos = videos[: args.max_videos]
    if not videos:
        raise RuntimeError("No videos found")

    dst_root.mkdir(parents=True, exist_ok=True)
    crop_root.mkdir(parents=True, exist_ok=True)

    tasks = [
        (
            video,
            str(src_subset_dir),
            str(crop_root),
            args.out_size,
            args.exemplar_size,
            args.context_amount,
            args.jpeg_quality,
            args.overwrite,
        )
        for video in videos
    ]

    metadata: dict[str, Any] = {}
    warnings: list[str] = []
    workers = max(1, min(args.num_workers, len(tasks)))
    if workers == 1:
        iterator = map(process_video, tasks)
    else:
        pool = Pool(processes=workers)
        iterator = pool.imap_unordered(process_video, tasks)

    try:
        for video_name, video_data, video_warnings in tqdm(iterator, total=len(tasks), ncols=100):
            if video_data:
                metadata[video_name] = video_data
            warnings.extend(video_warnings)
    finally:
        if workers != 1:
            pool.close()
            pool.join()

    tmp_anno_path = anno_path.with_suffix(".json.tmp")
    tmp_anno_path.write_text(json.dumps(metadata, sort_keys=True), encoding="utf-8")
    tmp_anno_path.replace(anno_path)

    print(f"videos: {len(metadata)}/{len(videos)}")
    print(f"annotation: {anno_path}")
    print(f"crops: {crop_root}")
    if warnings:
        warning_path = dst_root / f"{args.subset}_prepare_warnings.txt"
        warning_path.write_text("\n".join(warnings) + "\n", encoding="utf-8")
        print(f"warnings: {len(warnings)} written to {warning_path}")


if __name__ == "__main__":
    main()
