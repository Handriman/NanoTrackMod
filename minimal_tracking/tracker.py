# Copyright (c) SenseTime. All Rights Reserved.
# Adapted from NanoTrack: explicit config/device, inference only, simplified names.
"""Crop the search region, run the model, and update a single object's box."""

import cv2
import numpy as np
import torch


class Tracker:
    def __init__(self, model, config):
        self.model = model
        self.device = next(model.parameters()).device
        self.params = config['TRACK']
        size = self.params['OUTPUT_SIZE']
        stride = config['POINT']['STRIDE']
        axis = (np.arange(size) - size // 2) * stride
        x, y = np.meshgrid(axis, axis)
        self.points = np.stack([x.ravel(), y.ravel()], axis=1).astype(np.float32)
        self.window = np.outer(np.hanning(size), np.hanning(size)).ravel()

    def crop(self, frame, center, original_size, output_size):
        """Square BGR crop; pad with first-frame mean, resize, convert to NCHW.

        The model expects float32 values in 0..255, without RGB conversion
        or ImageNet normalization. Rounding matches the original tracker.
        """
        original_size = max(1, int(original_size))
        half = (original_size + 1) / 2
        left, top = np.floor(center - half + 0.5).astype(int)
        right, bottom = left + original_size, top + original_size
        height, width = frame.shape[:2]
        pad_left, pad_top = max(0, -left), max(0, -top)
        pad_right, pad_bottom = max(0, right - width), max(0, bottom - height)
        if any((pad_left, pad_top, pad_right, pad_bottom)):
            padded = np.empty((height + pad_top + pad_bottom,
                               width + pad_left + pad_right, 3), dtype=np.uint8)
            padded[:] = self.channel_average
            padded[pad_top:pad_top + height, pad_left:pad_left + width] = frame
            frame = padded
            left, right = left + pad_left, right + pad_left
            top, bottom = top + pad_top, bottom + pad_top
        patch = frame[top:bottom, left:right]
        if original_size != output_size:
            patch = cv2.resize(patch, (output_size, output_size))
        tensor = torch.from_numpy(patch.transpose(2, 0, 1).copy()).float()
        return tensor.unsqueeze(0).to(self.device)

    def context_size(self):
        context = self.params['CONTEXT_AMOUNT'] * self.size.sum()
        return np.sqrt(np.prod(self.size + context))

    @torch.inference_mode()
    def init(self, frame, box):
        """box = (x, y, width, height), in original frame pixels."""
        x, y, width, height = box
        if not np.isfinite(box).all() or width <= 0 or height <= 0:
            raise ValueError('The initial box must have finite coordinates and positive size')
        if x < 0 or y < 0 or x + width > frame.shape[1] or y + height > frame.shape[0]:
            raise ValueError('The initial box must fit inside the first frame')
        self.center = np.array([x + (width - 1) / 2, y + (height - 1) / 2])
        self.size = np.array([width, height], dtype=np.float64)
        self.channel_average = frame.mean(axis=(0, 1))
        template = self.crop(frame, self.center, round(self.context_size()),
                             self.params['EXEMPLAR_SIZE'])
        self.model.template(template)

    @staticmethod
    def padded_size(width, height):
        padding = (width + height) / 2
        return np.sqrt((width + padding) * (height + padding))

    @staticmethod
    def symmetric_ratio(ratio):
        return np.maximum(ratio, 1 / ratio)

    @torch.inference_mode()
    def track(self, frame):
        scale = self.params['EXEMPLAR_SIZE'] / self.context_size()
        search_size = self.context_size() * (
            self.params['INSTANCE_SIZE'] / self.params['EXEMPLAR_SIZE'])
        search = self.crop(frame, self.center, round(search_size),
                           self.params['INSTANCE_SIZE'])
        logits, distances = self.model.track(search)
        score = logits[0].softmax(dim=0)[1].flatten().cpu().numpy()
        distances = distances[0].reshape(4, -1).cpu().numpy()
        if score.size != len(self.points):
            raise ValueError('Model output does not match TRACK.OUTPUT_SIZE')

        # Decode distances into candidate centers and sizes in search pixels.
        left = self.points[:, 0] - distances[0]
        top = self.points[:, 1] - distances[1]
        right = self.points[:, 0] + distances[2]
        bottom = self.points[:, 1] + distances[3]
        width, height = right - left, bottom - top
        scale_change = self.symmetric_ratio(
            self.padded_size(width, height) /
            self.padded_size(*(self.size * scale)))
        aspect_change = self.symmetric_ratio(
            (self.size[0] / self.size[1]) / (width / height))
        penalty = np.exp(-(scale_change * aspect_change - 1) * self.params['PENALTY_K'])
        penalized_score = penalty * score
        influence = self.params['WINDOW_INFLUENCE']
        ranked_score = penalized_score * (1 - influence) + self.window * influence
        best = int(ranked_score.argmax())

        offset = np.array([(left[best] + right[best]) / 2,
                           (top[best] + bottom[best]) / 2]) / scale
        candidate_size = np.array([width[best], height[best]]) / scale
        learning_rate = penalty[best] * score[best] * self.params['LR']
        self.center += offset
        self.size = self.size * (1 - learning_rate) + candidate_size * learning_rate

        frame_height, frame_width = frame.shape[:2]
        self.center = np.clip(self.center, [0, 0], [frame_width, frame_height])
        self.size = np.maximum(10, np.minimum(self.size, [frame_width, frame_height]))
        box = np.concatenate([self.center - self.size / 2, self.size])
        return box.tolist(), float(score[best])
