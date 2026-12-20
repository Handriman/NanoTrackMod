#!/usr/bin/env python3
"""Compare NanoTrack PyTorch and ONNX raw outputs on identical image crops."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnx
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nanotrack.core.config import cfg
from nanotrack.models.model_builder import ModelBuilder
from nanotrack.tracker.base_tracker import SiameseTracker
from nanotrack.tracker.nano_tracker import NanoTracker
from nanotrack.utils.bbox import get_axis_aligned_bbox


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_model(snapshot: Path) -> tuple[ModelBuilder, dict[str, Any]]:
    checkpoint = torch.load(snapshot, map_location="cpu", weights_only=False)
    state = checkpoint.get("state_dict", checkpoint)
    state = {key.removeprefix("module."): value for key, value in state.items()}
    model = ModelBuilder().cpu().eval()
    model.load_state_dict(state, strict=True)
    metadata = {
        "path": str(snapshot),
        "sha256": sha256(snapshot),
        "epoch": checkpoint.get("epoch") if isinstance(checkpoint, dict) else None,
        "state_tensors": len(state),
        "state_values": int(sum(value.numel() for value in state.values())),
    }
    return model, metadata


def tensor_outputs(model: ModelBuilder, template: np.ndarray, search: np.ndarray) -> dict[str, np.ndarray]:
    z = torch.from_numpy(template)
    x = torch.from_numpy(search)
    with torch.inference_mode():
        zf = model.backbone(z)
        xf = model.backbone(x)
        if cfg.ADJUST.ADJUST:
            zf = model.neck(zf)
            xf = model.neck(xf)
        cls, loc = model.ban_head(zf, xf)
    return {
        "zf": zf.detach().cpu().numpy(),
        "xf": xf.detach().cpu().numpy(),
        "cls": cls.detach().cpu().numpy(),
        "loc": loc.detach().cpu().numpy(),
    }


def export_model(model: ModelBuilder, directory: Path) -> tuple[Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    backbone_path = directory / "baseline_backbone.onnx"
    head_path = directory / "baseline_head.onnx"
    dummy_x = torch.zeros((1, 3, 255, 255), dtype=torch.float32)
    dummy_zf = torch.zeros((1, 96, 8, 8), dtype=torch.float32)
    dummy_xf = torch.zeros((1, 96, 16, 16), dtype=torch.float32)
    with torch.inference_mode():
        torch.onnx.export(
            model.backbone, dummy_x, backbone_path,
            input_names=["input"], output_names=["output"],
            opset_version=14, dynamo=False,
        )
        torch.onnx.export(
            model.ban_head, (dummy_zf, dummy_xf), head_path,
            input_names=["input1", "input2"], output_names=["output1", "output2"],
            opset_version=14, dynamo=False,
        )
    return backbone_path, head_path


def opencv_outputs(backbone_path: Path, head_path: Path, template: np.ndarray, search: np.ndarray) -> dict[str, np.ndarray]:
    backbone = cv2.dnn.readNetFromONNX(str(backbone_path))
    head = cv2.dnn.readNetFromONNX(str(head_path))
    backbone.setInput(template)
    zf = backbone.forward()
    backbone.setInput(search)
    xf = backbone.forward()
    head.setInput(zf, "input1")
    head.setInput(xf, "input2")
    cls, loc = head.forward(["output1", "output2"])
    return {"zf": zf, "xf": xf, "cls": cls, "loc": loc}


def compare(left: np.ndarray, right: np.ndarray) -> dict[str, Any]:
    left64 = left.astype(np.float64)
    right64 = right.astype(np.float64)
    delta = left64 - right64
    denom = np.linalg.norm(left64.ravel()) * np.linalg.norm(right64.ravel())
    return {
        "shape_equal": left.shape == right.shape,
        "shape": list(left.shape),
        "max_abs": float(np.max(np.abs(delta))),
        "mean_abs": float(np.mean(np.abs(delta))),
        "rmse": float(np.sqrt(np.mean(delta * delta))),
        "cosine": float(np.dot(left64.ravel(), right64.ravel()) / denom) if denom else None,
        "left_min": float(np.min(left64)),
        "left_max": float(np.max(left64)),
        "right_min": float(np.min(right64)),
        "right_max": float(np.max(right64)),
    }


def opencv_runner_subwindow(
    image: np.ndarray,
    position: np.ndarray,
    model_size: int,
    original_size: int,
    average: np.ndarray,
) -> np.ndarray:
    """Independent NumPy copy of OpenCVDNNNanoTracker._get_subwindow."""
    size = original_size
    image_size = image.shape
    center_offset = (original_size + 1) / 2
    xmin = np.floor(position[0] - center_offset + 0.5)
    xmax = xmin + size - 1
    ymin = np.floor(position[1] - center_offset + 0.5)
    ymax = ymin + size - 1
    left = int(max(0.0, -xmin))
    top = int(max(0.0, -ymin))
    right = int(max(0.0, xmax - image_size[1] + 1))
    bottom = int(max(0.0, ymax - image_size[0] + 1))
    xmin, xmax = xmin + left, xmax + left
    ymin, ymax = ymin + top, ymax + top
    rows, cols, channels = image.shape
    if any((top, bottom, left, right)):
        padded = np.zeros((rows + top + bottom, cols + left + right, channels), np.uint8)
        padded[top:top + rows, left:left + cols, :] = image
        if top:
            padded[:top, left:left + cols, :] = average
        if bottom:
            padded[rows + top:, left:left + cols, :] = average
        if left:
            padded[:, :left, :] = average
        if right:
            padded[:, cols + left:, :] = average
        patch = padded[int(ymin):int(ymax + 1), int(xmin):int(xmax + 1), :]
    else:
        patch = image[int(ymin):int(ymax + 1), int(xmin):int(xmax + 1), :]
    if model_size != original_size:
        patch = cv2.resize(patch, (model_size, model_size))
    return patch.transpose(2, 0, 1)[None].astype(np.float32)


def numpy_decoder(cls: np.ndarray, loc: np.ndarray, stride: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    size = cls.shape[2]
    origin = -(size // 2) * stride
    xs, ys = np.meshgrid(
        [origin + stride * index for index in range(size)],
        [origin + stride * index for index in range(size)],
    )
    points = np.stack([xs.flatten(), ys.flatten()], axis=1).astype(np.float32)
    logits = cls.transpose(1, 2, 3, 0).reshape(2, -1).T
    logits = logits - logits.max(axis=1, keepdims=True)
    probabilities = np.exp(logits)
    score = (probabilities / probabilities.sum(axis=1, keepdims=True))[:, 1]
    distances = loc.transpose(1, 2, 3, 0).reshape(4, -1).copy()
    x1 = points[:, 0] - distances[0]
    y1 = points[:, 1] - distances[1]
    x2 = points[:, 0] + distances[2]
    y2 = points[:, 1] + distances[3]
    boxes = np.stack([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1])
    return points, score, boxes


def numpy_track_result(
    cls: np.ndarray,
    loc: np.ndarray,
    center: np.ndarray,
    size: np.ndarray,
    boundary: tuple[int, int],
) -> dict[str, Any]:
    _, score, boxes = numpy_decoder(cls, loc, cfg.POINT.STRIDE)

    def change(value: np.ndarray) -> np.ndarray:
        return np.maximum(value, 1.0 / value)

    def padded_size(width: np.ndarray, height: np.ndarray) -> np.ndarray:
        padding = (width + height) * 0.5
        return np.sqrt((width + padding) * (height + padding))

    context_w = size[0] + cfg.TRACK.CONTEXT_AMOUNT * np.sum(size)
    context_h = size[1] + cfg.TRACK.CONTEXT_AMOUNT * np.sum(size)
    scale_z = cfg.TRACK.EXEMPLAR_SIZE / np.sqrt(context_w * context_h)
    scale_change = change(
        padded_size(boxes[2], boxes[3]) /
        padded_size(size[0] * scale_z, size[1] * scale_z))
    ratio_change = change((size[0] / size[1]) / (boxes[2] / boxes[3]))
    penalty = np.exp(-(ratio_change * scale_change - 1) * cfg.TRACK.PENALTY_K)
    window = np.outer(np.hanning(cfg.TRACK.OUTPUT_SIZE), np.hanning(cfg.TRACK.OUTPUT_SIZE)).flatten()
    penalized = penalty * score
    penalized = penalized * (1 - cfg.TRACK.WINDOW_INFLUENCE) + window * cfg.TRACK.WINDOW_INFLUENCE
    best = int(np.argmax(penalized))
    selected = boxes[:, best] / scale_z
    learning_rate = penalty[best] * score[best] * cfg.TRACK.LR
    cx = float(selected[0] + center[0])
    cy = float(selected[1] + center[1])
    width = float(size[0] * (1 - learning_rate) + selected[2] * learning_rate)
    height = float(size[1] * (1 - learning_rate) + selected[3] * learning_rate)
    cx = max(0.0, min(cx, boundary[1]))
    cy = max(0.0, min(cy, boundary[0]))
    width = max(10.0, min(width, boundary[1]))
    height = max(10.0, min(height, boundary[0]))
    return {
        "bbox": [cx - width / 2, cy - height / 2, width, height],
        "best_score": float(score[best]),
        "best_index": best,
    }


def describe_onnx(path: Path) -> dict[str, Any]:
    model = onnx.load(path)
    return {
        "path": str(path),
        "sha256": sha256(path),
        "producer": model.producer_name,
        "producer_version": model.producer_version,
        "ir_version": model.ir_version,
        "opsets": {item.domain or "ai.onnx": item.version for item in model.opset_import},
        "nodes": len(model.graph.node),
        "operators": dict(sorted(Counter(node.op_type for node in model.graph.node).items())),
        "initializers": len(model.graph.initializer),
        "initializer_values": int(sum(np.prod(item.dims, dtype=np.int64) for item in model.graph.initializer)),
        "inputs": [item.name for item in model.graph.input],
        "outputs": [item.name for item in model.graph.output],
    }


def make_crops(dataset_root: Path, video: str, search_frame: int) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    video_dir = dataset_root / "val" / video
    frame_paths = sorted(video_dir.glob("*.jpg"))
    gt = np.loadtxt(video_dir / "groundtruth.txt", delimiter=",", dtype=np.float64)
    if gt.ndim == 1:
        gt = gt.reshape(1, 4)
    if search_frame < 2 or search_frame > len(frame_paths):
        raise ValueError(f"search-frame must be in [2, {len(frame_paths)}]")
    first = cv2.imread(str(frame_paths[0]), cv2.IMREAD_COLOR)
    search_image = cv2.imread(str(frame_paths[search_frame - 1]), cv2.IMREAD_COLOR)
    if first is None or search_image is None:
        raise RuntimeError("Failed to read template/search images")

    cx, cy, width, height = get_axis_aligned_bbox(np.asarray(gt[0]))
    init_bbox = [cx - (width - 1) / 2, cy - (height - 1) / 2, width, height]
    center = np.array([init_bbox[0] + (width - 1) / 2, init_bbox[1] + (height - 1) / 2])
    size = np.array([width, height])
    w_z = size[0] + cfg.TRACK.CONTEXT_AMOUNT * np.sum(size)
    h_z = size[1] + cfg.TRACK.CONTEXT_AMOUNT * np.sum(size)
    s_z = np.sqrt(w_z * h_z)
    s_x = s_z * cfg.TRACK.INSTANCE_SIZE / cfg.TRACK.EXEMPLAR_SIZE
    avg = np.mean(first, axis=(0, 1))

    cropper = SiameseTracker()
    template = cropper.get_subwindow(first, center, cfg.TRACK.EXEMPLAR_SIZE, round(s_z), avg).numpy()
    search = cropper.get_subwindow(search_image, center, cfg.TRACK.INSTANCE_SIZE, round(s_x), avg).numpy()
    onnx_template = opencv_runner_subwindow(first, center, cfg.TRACK.EXEMPLAR_SIZE, round(s_z), avg)
    onnx_search = opencv_runner_subwindow(search_image, center, cfg.TRACK.INSTANCE_SIZE, round(s_x), avg)
    details = {
        "video": video,
        "template_frame": frame_paths[0].name,
        "search_frame": frame_paths[search_frame - 1].name,
        "initial_gt_xywh": gt[0].tolist(),
        "tracker_init_bbox_xywh": [float(value) for value in init_bbox],
        "center": center.tolist(),
        "size": size.tolist(),
        "channel_average_bgr": avg.tolist(),
        "s_z_unrounded": float(s_z),
        "s_z_rounded": round(float(s_z)),
        "s_x_unrounded": float(s_x),
        "s_x_rounded": round(float(s_x)),
        "template_shape_nchw": list(template.shape),
        "search_shape_nchw": list(search.shape),
        "input_dtype": str(template.dtype),
        "channel_order": "BGR (cv2.imread, no channel swap)",
        "normalization": "none (raw 0..255 converted to float32)",
        "template_channel_means_bgr": template.mean(axis=(0, 2, 3)).tolist(),
        "search_channel_means_bgr": search.mean(axis=(0, 2, 3)).tolist(),
        "template_range": [float(template.min()), float(template.max())],
        "search_range": [float(search.min()), float(search.max())],
        "pytorch_vs_onnx_runner_template_crop": compare(template, onnx_template),
        "pytorch_vs_onnx_runner_search_crop": compare(search, onnx_search),
    }
    return template, search, details


def checkpoint_comparison(left: ModelBuilder, right: ModelBuilder) -> dict[str, Any]:
    left_state = left.state_dict()
    right_state = right.state_dict()
    exact = 0
    values = 0
    squared = 0.0
    max_abs = 0.0
    for key in left_state:
        a = left_state[key].detach().cpu().double()
        b = right_state[key].detach().cpu().double()
        exact += int(torch.equal(a, b))
        if torch.is_floating_point(left_state[key]):
            delta = a - b
            values += delta.numel()
            squared += float(torch.sum(delta * delta))
            max_abs = max(max_abs, float(torch.max(torch.abs(delta))))
    return {
        "same_keys": list(left_state) == list(right_state),
        "tensors": len(left_state),
        "exact_equal_tensors": exact,
        "floating_values": values,
        "rmse_floating_values": float(np.sqrt(squared / values)),
        "max_abs_floating": max_abs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="models/config/configv3_base.yaml")
    parser.add_argument("--baseline", default="models/snapshot/baseline_e49.pth")
    parser.add_argument("--official-pth", default="models/pretrained/nanotrackv3.pth")
    parser.add_argument("--official-backbone", default="models/nanotrackv3/nanotrack_backbone.onnx")
    parser.add_argument("--official-head", default="models/nanotrackv3/nanotrack_head.onnx")
    parser.add_argument("--dataset-root", default="my_got10k")
    parser.add_argument("--video", default="GOT-10k_Val_000001")
    parser.add_argument("--search-frame", type=int, default=2)
    parser.add_argument("--random-probes", type=int, default=2)
    parser.add_argument("--output-dir", default="reports/onnx_raw_compare")
    args = parser.parse_args()

    cfg.merge_from_file(args.config)
    cfg.CUDA = False
    torch.set_num_threads(1)
    torch.manual_seed(0)

    output_dir = Path(args.output_dir)
    baseline_export_dir = output_dir / "baseline_onnx"
    output_dir.mkdir(parents=True, exist_ok=True)

    template, search, crops = make_crops(Path(args.dataset_root), args.video, args.search_frame)
    baseline_model, baseline_meta = load_model(Path(args.baseline))
    official_model, official_meta = load_model(Path(args.official_pth))
    baseline_pt = tensor_outputs(baseline_model, template, search)
    official_pt = tensor_outputs(official_model, template, search)

    exported_backbone, exported_head = export_model(baseline_model, baseline_export_dir)
    baseline_onnx = opencv_outputs(exported_backbone, exported_head, template, search)
    official_onnx = opencv_outputs(
        Path(args.official_backbone), Path(args.official_head), template, search)

    random_probe_results: list[dict[str, Any]] = []
    generator = np.random.default_rng(20260714)
    for probe_index in range(args.random_probes):
        random_template = generator.integers(0, 256, (1, 3, 127, 127), dtype=np.uint8).astype(np.float32)
        random_search = generator.integers(0, 256, (1, 3, 255, 255), dtype=np.uint8).astype(np.float32)
        baseline_random_pt = tensor_outputs(baseline_model, random_template, random_search)
        official_random_pt = tensor_outputs(official_model, random_template, random_search)
        baseline_random_onnx = opencv_outputs(
            exported_backbone, exported_head, random_template, random_search)
        official_random_onnx = opencv_outputs(
            Path(args.official_backbone), Path(args.official_head), random_template, random_search)
        random_probe_results.append({
            "index": probe_index,
            "baseline_pytorch_vs_exported_onnx": {
                name: compare(baseline_random_pt[name], baseline_random_onnx[name])
                for name in baseline_random_pt
            },
            "official_pth_vs_official_onnx": {
                name: compare(official_random_pt[name], official_random_onnx[name])
                for name in official_random_pt
            },
        })

    pytorch_tracker = NanoTracker(baseline_model)
    pytorch_score = pytorch_tracker._convert_score(torch.from_numpy(baseline_pt["cls"].copy()))
    pytorch_boxes = pytorch_tracker._convert_bbox(
        torch.from_numpy(baseline_pt["loc"].copy()), pytorch_tracker.points.copy())
    numpy_points, numpy_score, numpy_boxes = numpy_decoder(
        baseline_pt["cls"], baseline_pt["loc"], cfg.POINT.STRIDE)

    video_dir = Path(args.dataset_root) / "val" / args.video
    frame_paths = sorted(video_dir.glob("*.jpg"))
    first_image = cv2.imread(str(frame_paths[0]), cv2.IMREAD_COLOR)
    search_image = cv2.imread(str(frame_paths[args.search_frame - 1]), cv2.IMREAD_COLOR)
    init_bbox = crops["tracker_init_bbox_xywh"]
    pytorch_pipeline = NanoTracker(baseline_model)
    pytorch_pipeline.init(first_image, init_bbox)
    pytorch_track_result = pytorch_pipeline.track(search_image)
    onnx_track_result = numpy_track_result(
        baseline_onnx["cls"], baseline_onnx["loc"],
        np.asarray(crops["center"]), np.asarray(crops["size"]), search_image.shape[:2])
    official_pytorch_pipeline = NanoTracker(official_model)
    official_pytorch_pipeline.init(first_image, init_bbox)
    official_pytorch_track_result = official_pytorch_pipeline.track(search_image)
    official_onnx_track_result = numpy_track_result(
        official_onnx["cls"], official_onnx["loc"],
        np.asarray(crops["center"]), np.asarray(crops["size"]), search_image.shape[:2])

    report: dict[str, Any] = {
        "config": str(Path(args.config)),
        "config_values": {
            "backbone": cfg.BACKBONE.TYPE,
            "used_layers": list(cfg.BACKBONE.KWARGS.used_layers),
            "ban_head": cfg.BAN.TYPE,
            "stride": cfg.POINT.STRIDE,
            "output_size": cfg.TRACK.OUTPUT_SIZE,
            "exemplar_size": cfg.TRACK.EXEMPLAR_SIZE,
            "instance_size": cfg.TRACK.INSTANCE_SIZE,
            "context_amount": cfg.TRACK.CONTEXT_AMOUNT,
        },
        "crops": crops,
        "checkpoints": {
            "baseline": baseline_meta,
            "official_pth": official_meta,
            "baseline_vs_official": checkpoint_comparison(baseline_model, official_model),
        },
        "onnx_graphs": {
            "official_backbone": describe_onnx(Path(args.official_backbone)),
            "official_head": describe_onnx(Path(args.official_head)),
            "exported_baseline_backbone": describe_onnx(exported_backbone),
            "exported_baseline_head": describe_onnx(exported_head),
        },
        "comparisons": {
            "baseline_pytorch_vs_exported_onnx": {
                name: compare(baseline_pt[name], baseline_onnx[name]) for name in baseline_pt
            },
            "official_pth_vs_official_onnx": {
                name: compare(official_pt[name], official_onnx[name]) for name in official_pt
            },
            "baseline_pytorch_vs_official_onnx": {
                name: compare(baseline_pt[name], official_onnx[name]) for name in baseline_pt
            },
            "baseline_pytorch_vs_official_pth": {
                name: compare(baseline_pt[name], official_pt[name]) for name in baseline_pt
            },
        },
        "random_probes": random_probe_results,
        "decoder": {
            "point_grid": {
                "shape": list(numpy_points.shape),
                "first": numpy_points[0].tolist(),
                "center": numpy_points[len(numpy_points) // 2].tolist(),
                "last": numpy_points[-1].tolist(),
                "stride": cfg.POINT.STRIDE,
                "pytorch_vs_numpy": compare(pytorch_tracker.points, numpy_points),
            },
            "score_pytorch_vs_onnx_formula": compare(pytorch_score, numpy_score),
            "loc_pytorch_vs_onnx_formula": compare(pytorch_boxes, numpy_boxes),
        },
        "tracker_pipeline": {
            "baseline": {
                "pytorch": {
                    "bbox": [float(value) for value in pytorch_track_result["bbox"]],
                    "best_score": float(pytorch_track_result["best_score"]),
                },
                "exported_onnx_with_opencv_pipeline": onnx_track_result,
                "bbox_comparison": compare(
                    np.asarray(pytorch_track_result["bbox"]), np.asarray(onnx_track_result["bbox"])),
                "score_abs_difference": abs(
                    float(pytorch_track_result["best_score"]) - onnx_track_result["best_score"]),
            },
            "official": {
                "pytorch_pth": {
                    "bbox": [float(value) for value in official_pytorch_track_result["bbox"]],
                    "best_score": float(official_pytorch_track_result["best_score"]),
                },
                "official_onnx_with_opencv_pipeline": official_onnx_track_result,
                "bbox_comparison": compare(
                    np.asarray(official_pytorch_track_result["bbox"]),
                    np.asarray(official_onnx_track_result["bbox"])),
                "score_abs_difference": abs(
                    float(official_pytorch_track_result["best_score"]) -
                    official_onnx_track_result["best_score"]),
            },
        },
    }
    report_path = output_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"report: {report_path}")
    print(f"crops: template={template.shape} search={search.shape} order=BGR normalization=none")
    for group, comparisons in report["comparisons"].items():
        print(group)
        for name, metrics in comparisons.items():
            print(f"  {name}: max_abs={metrics['max_abs']:.9g} mean_abs={metrics['mean_abs']:.9g} cosine={metrics['cosine']:.9g}")


if __name__ == "__main__":
    main()
