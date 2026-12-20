"""Interactive NanoTrack demo for a webcam, video, or image directory."""

import argparse
from pathlib import Path
import re
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nanotrack.core.config import cfg
from nanotrack.models.model_builder import ModelBuilder
from nanotrack.tracker.tracker_builder import build_tracker
from nanotrack.utils.model_load import load_pretrain


VIDEO_SUFFIXES = {'.avi', '.mp4', '.mov', '.mkv'}
IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png', '.bmp'}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='models/config/configv3.yaml')
    parser.add_argument('--snapshot', default='models/pretrained/nanotrackv3.pth')
    parser.add_argument('--video_name', default='',
                        help='Video or image directory; omit to use the webcam')
    parser.add_argument('--bbox', type=int, nargs=4, metavar=('X', 'Y', 'W', 'H'),
                        help='Initial box; otherwise select it on the first frame')
    parser.add_argument('--save', action='store_true', help='Save tracking video')
    return parser.parse_args(argv)


def is_video(video_name):
    return Path(video_name).suffix.lower() in VIDEO_SUFFIXES


def get_frames(video_name):
    if not video_name or is_video(video_name):
        cap = cv2.VideoCapture(video_name if video_name else 0)
        try:
            if not cap.isOpened():
                raise RuntimeError('Could not open {}'.format(video_name or 'webcam'))
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                yield frame
        finally:
            cap.release()
    else:
        directory = Path(video_name)
        if not directory.is_dir():
            raise FileNotFoundError('Image directory does not exist: {}'.format(directory))
        images = sorted(
            (path for path in directory.iterdir()
             if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES),
            key=lambda path: [int(part) if part.isdigit() else part.lower()
                              for part in re.split(r'(\d+)', path.name)])
        if not images:
            raise ValueError('No images found in {}'.format(directory))
        for path in images:
            frame = cv2.imread(str(path))
            if frame is None:
                raise ValueError('Could not read image: {}'.format(path))
            yield frame


def create_video_writer(video_name, frame):
    fps = 30.0
    if video_name and is_video(video_name):
        cap = cv2.VideoCapture(video_name)
        try:
            source_fps = cap.get(cv2.CAP_PROP_FPS)
            if np.isfinite(source_fps) and source_fps > 0:
                fps = source_fps
        finally:
            cap.release()
    source = Path(video_name) if video_name else Path('webcam')
    output = source.with_name(source.stem + '_tracking.mp4')
    writer = cv2.VideoWriter(
        str(output), cv2.VideoWriter_fourcc(*'mp4v'), fps,
        (frame.shape[1], frame.shape[0]))
    if not writer.isOpened():
        writer.release()
        raise RuntimeError('Could not create output video: {}'.format(output))
    return writer


def main(argv=None):
    args = parse_args(argv)
    if args.bbox is not None and (args.bbox[2] <= 0 or args.bbox[3] <= 0):
        raise ValueError('Initial box width and height must be positive')
    torch.set_num_threads(1)
    cfg.merge_from_file(args.config)
    cfg.CUDA = cfg.CUDA and torch.cuda.is_available()
    device = torch.device('cuda' if cfg.CUDA else 'cpu')
    model = load_pretrain(ModelBuilder(), args.snapshot).to(device).eval()
    tracker = build_tracker(model)
    video_name = Path(args.video_name).stem if args.video_name else 'webcam'
    frames = get_frames(args.video_name)
    video_writer = None
    initialized = False
    try:
        cv2.namedWindow(video_name, cv2.WINDOW_NORMAL)
        with torch.inference_mode():
            for frame in frames:
                if not initialized:
                    bbox = args.bbox
                    if bbox is None:
                        bbox = cv2.selectROI(video_name, frame, False, False)
                    if bbox[2] <= 0 or bbox[3] <= 0:
                        break
                    tracker.init(frame, bbox)
                    initialized = True
                    if args.save:
                        video_writer = create_video_writer(args.video_name, frame)
                else:
                    outputs = tracker.track(frame)
                    bbox = outputs['bbox']
                x, y, width, height = map(int, bbox)
                cv2.rectangle(frame, (x, y), (x + width, y + height),
                              (0, 255, 0), 3)
                cv2.imshow(video_name, frame)
                if video_writer is not None:
                    video_writer.write(frame)
                if cv2.waitKey(1) & 0xFF in (27, ord('q')):
                    break
    finally:
        frames.close()
        if video_writer is not None:
            video_writer.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
