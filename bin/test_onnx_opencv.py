# Copyright (c) SenseTime. All Rights Reserved.

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
from __future__ import unicode_literals

import argparse
import os
import sys

import cv2
import numpy as np
from tqdm import tqdm

sys.path.append(os.getcwd())

from bin.eval import eval
from nanotrack.core.config import cfg
from nanotrack.utils.bbox import get_axis_aligned_bbox
from toolkit.datasets import DatasetFactory


class OpenCVDNNNanoTracker(object):
    def __init__(self, backbone_path, head_path, num_branches=1,
                 template_backbone_path=''):
        self.backbone = cv2.dnn.readNetFromONNX(backbone_path)
        self.template_backbone = cv2.dnn.readNetFromONNX(
            template_backbone_path) if template_backbone_path else \
            self.backbone
        self.head = cv2.dnn.readNetFromONNX(head_path)
        self.num_branches = num_branches
        self.backbone_output_names = [
            'output{}'.format(index) for index in range(num_branches)]
        self.window = None
        self.points = None

    def _get_subwindow(self, im, pos, model_sz, original_sz, avg_chans):
        if isinstance(pos, float):
            pos = [pos, pos]
        sz = original_sz
        im_sz = im.shape
        c = (original_sz + 1) / 2
        context_xmin = np.floor(pos[0] - c + 0.5)
        context_xmax = context_xmin + sz - 1
        context_ymin = np.floor(pos[1] - c + 0.5)
        context_ymax = context_ymin + sz - 1
        left_pad = int(max(0.0, -context_xmin))
        top_pad = int(max(0.0, -context_ymin))
        right_pad = int(max(0.0, context_xmax - im_sz[1] + 1))
        bottom_pad = int(max(0.0, context_ymax - im_sz[0] + 1))

        context_xmin = context_xmin + left_pad
        context_xmax = context_xmax + left_pad
        context_ymin = context_ymin + top_pad
        context_ymax = context_ymax + top_pad

        r, c, k = im.shape
        if any([top_pad, bottom_pad, left_pad, right_pad]):
            te_im = np.zeros((r + top_pad + bottom_pad,
                              c + left_pad + right_pad, k), np.uint8)
            te_im[top_pad:top_pad + r, left_pad:left_pad + c, :] = im
            if top_pad:
                te_im[0:top_pad, left_pad:left_pad + c, :] = avg_chans
            if bottom_pad:
                te_im[r + top_pad:, left_pad:left_pad + c, :] = avg_chans
            if left_pad:
                te_im[:, 0:left_pad, :] = avg_chans
            if right_pad:
                te_im[:, c + left_pad:, :] = avg_chans
            im_patch = te_im[int(context_ymin):int(context_ymax + 1),
                             int(context_xmin):int(context_xmax + 1), :]
        else:
            im_patch = im[int(context_ymin):int(context_ymax + 1),
                          int(context_xmin):int(context_xmax + 1), :]

        if model_sz != original_sz:
            im_patch = cv2.resize(im_patch, (model_sz, model_sz))
        im_patch = im_patch.transpose(2, 0, 1)
        im_patch = im_patch[np.newaxis, :, :, :].astype(np.float32)
        return im_patch

    def _forward_backbone(self, patch, template=False):
        backbone = self.template_backbone if template else self.backbone
        backbone.setInput(patch)
        if self.num_branches == 1:
            return (backbone.forward(),)
        return tuple(backbone.forward(self.backbone_output_names))

    def _forward_head(self, zf, xf):
        if self.num_branches == 1:
            self.head.setInput(zf[0], "input1")
            self.head.setInput(xf[0], "input2")
        else:
            for index, feature in enumerate(zf):
                self.head.setInput(feature, 'template{}'.format(index))
            for index, feature in enumerate(xf):
                self.head.setInput(feature, 'search{}'.format(index))
        cls, loc = self.head.forward(["output1", "output2"])
        return cls, loc

    def _ensure_grids(self, score_size):
        if self.points is not None and self.window is not None:
            return
        hanning = np.hanning(score_size)
        self.window = np.outer(hanning, hanning).flatten()

        ori = -(score_size // 2) * cfg.POINT.STRIDE
        xs, ys = np.meshgrid(
            [ori + cfg.POINT.STRIDE * dx for dx in np.arange(0, score_size)],
            [ori + cfg.POINT.STRIDE * dy for dy in np.arange(0, score_size)])
        self.points = np.zeros((score_size * score_size, 2), dtype=np.float32)
        self.points[:, 0] = xs.astype(np.float32).flatten()
        self.points[:, 1] = ys.astype(np.float32).flatten()

    def _convert_score(self, score):
        score = score.transpose(1, 2, 3, 0).reshape(2, -1).transpose(1, 0)
        score = score - score.max(axis=1, keepdims=True)
        score = np.exp(score)
        score = score / score.sum(axis=1, keepdims=True)
        return score[:, 1]

    def _convert_bbox(self, delta):
        delta = delta.transpose(1, 2, 3, 0).reshape(4, -1)
        delta[0, :] = self.points[:, 0] - delta[0, :]
        delta[1, :] = self.points[:, 1] - delta[1, :]
        delta[2, :] = self.points[:, 0] + delta[2, :]
        delta[3, :] = self.points[:, 1] + delta[3, :]

        cx = (delta[0, :] + delta[2, :]) / 2
        cy = (delta[1, :] + delta[3, :]) / 2
        w = delta[2, :] - delta[0, :]
        h = delta[3, :] - delta[1, :]
        return np.stack([cx, cy, w, h], axis=0)

    def _bbox_clip(self, cx, cy, width, height, boundary):
        cx = max(0, min(cx, boundary[1]))
        cy = max(0, min(cy, boundary[0]))
        width = max(10, min(width, boundary[1]))
        height = max(10, min(height, boundary[0]))
        return cx, cy, width, height

    def init(self, img, bbox):
        self.center_pos = np.array([bbox[0] + (bbox[2] - 1) / 2,
                                    bbox[1] + (bbox[3] - 1) / 2])
        self.size = np.array([bbox[2], bbox[3]])

        w_z = self.size[0] + cfg.TRACK.CONTEXT_AMOUNT * np.sum(self.size)
        h_z = self.size[1] + cfg.TRACK.CONTEXT_AMOUNT * np.sum(self.size)
        s_z = round(np.sqrt(w_z * h_z))

        self.channel_average = np.mean(img, axis=(0, 1))
        z_crop = self._get_subwindow(img, self.center_pos,
                                     cfg.TRACK.EXEMPLAR_SIZE,
                                     s_z, self.channel_average)
        self.zf = self._forward_backbone(z_crop, template=True)

    def track(self, img):
        w_z = self.size[0] + cfg.TRACK.CONTEXT_AMOUNT * np.sum(self.size)
        h_z = self.size[1] + cfg.TRACK.CONTEXT_AMOUNT * np.sum(self.size)
        s_z = np.sqrt(w_z * h_z)
        scale_z = cfg.TRACK.EXEMPLAR_SIZE / s_z
        s_x = s_z * (cfg.TRACK.INSTANCE_SIZE / cfg.TRACK.EXEMPLAR_SIZE)
        x_crop = self._get_subwindow(img, self.center_pos,
                                     cfg.TRACK.INSTANCE_SIZE,
                                     round(s_x), self.channel_average)

        xf = self._forward_backbone(x_crop)
        cls, loc = self._forward_head(self.zf, xf)
        self._ensure_grids(cls.shape[2])

        score = self._convert_score(cls)
        pred_bbox = self._convert_bbox(loc)

        def change(r):
            return np.maximum(r, 1.0 / r)

        def sz(w, h):
            pad = (w + h) * 0.5
            return np.sqrt((w + pad) * (h + pad))

        s_c = change(sz(pred_bbox[2, :], pred_bbox[3, :]) /
                     sz(self.size[0] * scale_z, self.size[1] * scale_z))
        r_c = change((self.size[0] / self.size[1]) /
                     (pred_bbox[2, :] / pred_bbox[3, :]))
        penalty = np.exp(-(r_c * s_c - 1) * cfg.TRACK.PENALTY_K)

        pscore = penalty * score
        pscore = pscore * (1 - cfg.TRACK.WINDOW_INFLUENCE) + \
            self.window * cfg.TRACK.WINDOW_INFLUENCE
        best_idx = np.argmax(pscore)

        bbox = pred_bbox[:, best_idx] / scale_z
        lr = penalty[best_idx] * score[best_idx] * cfg.TRACK.LR
        cx = bbox[0] + self.center_pos[0]
        cy = bbox[1] + self.center_pos[1]
        width = self.size[0] * (1 - lr) + bbox[2] * lr
        height = self.size[1] * (1 - lr) + bbox[3] * lr

        cx, cy, width, height = self._bbox_clip(cx, cy, width,
                                                height, img.shape[:2])
        self.center_pos = np.array([cx, cy])
        self.size = np.array([width, height])

        return {
            "bbox": [cx - width / 2, cy - height / 2, width, height],
            "best_score": score[best_idx],
        }


class OpenCVDNNAsymNanoTracker(OpenCVDNNNanoTracker):
    """Three-graph Asym tracker with a detached first-frame K/V cache."""

    def __init__(self, template_encoder_path, search_encoder_path,
                 prediction_path):
        self.template_encoder = cv2.dnn.readNetFromONNX(
            template_encoder_path)
        self.search_encoder = cv2.dnn.readNetFromONNX(search_encoder_path)
        self.prediction = cv2.dnn.readNetFromONNX(prediction_path)
        self.window = None
        self.points = None

    def _forward_backbone(self, patch, template=False):
        if template:
            self.template_encoder.setInput(patch, 'image')
            outputs = self.template_encoder.forward(
                ['raw_z9', 'k8', 'v8', 'k9', 'v9'])
            for name, value in zip(
                    ('k8', 'v8', 'k9', 'v9'), outputs[1:]):
                if tuple(value.shape) != (1, 4, 64, 8):
                    raise ValueError(
                        '{} has invalid shape {}'.format(
                            name, tuple(value.shape)))
            return tuple(outputs)

        names = ('k8', 'v8', 'k9', 'v9')
        self.search_encoder.setInput(patch, 'image')
        for name, value in zip(names, self.zf[1:]):
            self.search_encoder.setInput(value, name)
        return (self.search_encoder.forward('raw_x9'),)

    def _forward_head(self, zf, xf):
        self.prediction.setInput(zf[0], 'raw_z9')
        self.prediction.setInput(xf[0], 'raw_x9')
        return self.prediction.forward(['cls', 'loc'])


parser = argparse.ArgumentParser(description="NanoTrack ONNX OpenCV-DNN evaluation")
parser.add_argument("--dataset", default="GOT-10k", type=str, help="dataset name")
parser.add_argument("--dataset_root", default="", type=str,
                    help="dataset root override; default is ./datasets/<dataset>")
parser.add_argument("--tracker_name", "-t", default="nanotrackv3_onnx_opencv",
                    type=str, help="tracker name")
parser.add_argument("--config", default="./models/config/configv3.yaml",
                    type=str, help="config file")
parser.add_argument("--backbone", default="./models/nanotrackv3/nanotrack_backbone.onnx",
                    type=str, help="ONNX backbone path")
parser.add_argument(
    "--template-backbone", default="", type=str,
    help="Optional static 127x127 backbone; defaults to --backbone")
parser.add_argument("--head", default="./models/nanotrackv3/nanotrack_head.onnx",
                    type=str, help="ONNX head path")
parser.add_argument('--template-encoder', default='', type=str,
                    help='Asym static template encoder ONNX')
parser.add_argument('--search-encoder', default='', type=str,
                    help='Asym static search encoder ONNX')
parser.add_argument('--prediction', default='', type=str,
                    help='Asym shared-neck prediction ONNX')
parser.add_argument("--save_path", default="./results", type=str,
                    help="tracking result output root")
parser.add_argument("--video", default="", type=str, help="eval one special video")
parser.add_argument("--vis", action="store_true", help="visualize tracking")
parser.add_argument("--skip_eval", action="store_true",
                    help="only save tracking results; do not run benchmark evaluation")
parser.add_argument("--tracker_path", "-p", default="./results", type=str,
                    help="tracker result path for evaluation")
parser.add_argument("--num", "-n", default=4, type=int, help="number of eval workers")
parser.add_argument("--show_video_level", "-s", dest="show_video_level",
                    action="store_true")
parser.set_defaults(show_video_level=False)
args = None


def main():
    global args
    args = parser.parse_args()
    cfg.merge_from_file(args.config)
    cfg.CUDA = False

    dataset_root = args.dataset_root if args.dataset_root else \
        os.path.join("./datasets", args.dataset)
    if cfg.BACKBONE.TYPE == 'mobilenetv3_small_v3_asym':
        required = (args.template_encoder, args.search_encoder,
                    args.prediction)
        if not all(required):
            raise ValueError(
                'Asym tracking requires --template-encoder, '
                '--search-encoder, and --prediction')
        tracker = OpenCVDNNAsymNanoTracker(*required)
    else:
        num_branches = int(cfg.BAN.KWARGS.get('num_branches', 1))
        tracker = OpenCVDNNNanoTracker(
            args.backbone, args.head, num_branches=num_branches,
            template_backbone_path=args.template_backbone)
    dataset = DatasetFactory.create_dataset(name=args.dataset,
                                            dataset_root=dataset_root,
                                            load_img=False)

    if args.dataset in ["VOT2016", "VOT2018", "VOT2019"]:
        raise NotImplementedError("OpenCV ONNX runner currently supports OPE datasets.")

    for _, video in tqdm(enumerate(dataset)):
        if args.video and video.name != args.video:
            continue

        pred_bboxes = []
        scores = []
        track_times = []
        for idx, (img, gt_bbox) in enumerate(video):
            tic = cv2.getTickCount()
            if idx == 0:
                cx, cy, w, h = get_axis_aligned_bbox(np.array(gt_bbox))
                gt_bbox_ = [cx - (w - 1) / 2, cy - (h - 1) / 2, w, h]
                tracker.init(img, gt_bbox_)
                pred_bbox = gt_bbox_
                scores.append(None)
                pred_bboxes.append(pred_bbox)
            else:
                outputs = tracker.track(img)
                pred_bbox = outputs["bbox"]
                scores.append(outputs["best_score"])
                pred_bboxes.append(pred_bbox)

            track_times.append((cv2.getTickCount() - tic) / cv2.getTickFrequency())

            if idx == 0:
                cv2.destroyAllWindows()
            if args.vis and idx > 0:
                gt_bbox = list(map(int, gt_bbox))
                draw_bbox = list(map(int, pred_bbox))
                cv2.rectangle(img, (gt_bbox[0], gt_bbox[1]),
                              (gt_bbox[0] + gt_bbox[2], gt_bbox[1] + gt_bbox[3]),
                              (0, 255, 0), 3)
                cv2.rectangle(img, (draw_bbox[0], draw_bbox[1]),
                              (draw_bbox[0] + draw_bbox[2],
                               draw_bbox[1] + draw_bbox[3]),
                              (0, 255, 255), 3)
                cv2.putText(img, str(idx), (40, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                cv2.imshow(video.name, img)
                cv2.waitKey(1)

        if args.dataset == "GOT-10k":
            video_path = os.path.join(args.save_path, args.dataset,
                                      args.tracker_name, video.name)
            os.makedirs(video_path, exist_ok=True)
            result_path = os.path.join(video_path, "{}_001.txt".format(video.name))
            with open(result_path, "w") as f:
                for x in pred_bboxes:
                    f.write(",".join([str(i) for i in x]) + "\n")
            result_path = os.path.join(video_path, "{}_time.txt".format(video.name))
            with open(result_path, "w") as f:
                for x in track_times:
                    f.write("{:.6f}\n".format(x))
        else:
            model_path = os.path.join(args.save_path, args.dataset, args.tracker_name)
            os.makedirs(model_path, exist_ok=True)
            result_path = os.path.join(model_path, "{}.txt".format(video.name))
            with open(result_path, "w") as f:
                for x in pred_bboxes:
                    f.write(",".join([str(i) for i in x]) + "\n")

    if not args.skip_eval:
        eval(args)


if __name__ == "__main__":
    main()
