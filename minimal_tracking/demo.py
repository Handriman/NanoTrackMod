"""Run MultiBAN / AsymNanoTrack on a video using OpenCV."""

import argparse
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
import yaml

from model import load_model
from tracker import Tracker


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=['multiban', 'multiban_lite', 'asymtrack',
                                          'baseline', 'nanotrackv2'],
                        default='multiban', help='Architecture and default tracking parameters')
    parser.add_argument('--checkpoint', type=Path, help='Trained .pth checkpoint; bundled weights if available')
    parser.add_argument('--video', required=True, help='Video path, or camera index such as 0')
    parser.add_argument('--config', type=Path, help='Override the bundled YAML config')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--bbox', nargs=4, type=float, metavar=('X', 'Y', 'W', 'H'),
                        help='Initial box on the first frame; otherwise select with the mouse')
    parser.add_argument('--output', type=Path, help='Save annotated video as .mp4')
    parser.add_argument('--no-display', action='store_true', help='Run without GUI; requires --bbox')
    parser.add_argument('--max-frames', type=int, help='Stop after this number of frames')
    args = parser.parse_args()
    if args.checkpoint is None:
        args.checkpoint = Path(__file__).parent / 'weights' / f'{args.model}.pth'
    if args.no_display and args.bbox is None:
        parser.error('--no-display requires --bbox X Y W H')
    if args.max_frames is not None and args.max_frames < 1:
        parser.error('--max-frames must be positive')
    if not args.checkpoint.is_file():
        parser.error(f'Checkpoint does not exist: {args.checkpoint}')
    if args.output and args.output.exists():
        parser.error(f'Output already exists: {args.output}')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable; use --device cpu or auto')
    return args


def main():
    args = parse_args()
    torch.set_num_threads(1)
    device = torch.device('cuda' if args.device == 'auto' and torch.cuda.is_available()
                          else 'cpu' if args.device == 'auto' else args.device)
    config_path = args.config or Path(__file__).parent / 'configs' / f'{args.model}.yaml'
    with config_path.open() as stream:
        config = yaml.safe_load(stream)
    tracker = Tracker(load_model(config, args.checkpoint, device), config)
    print(f'Model: {config["BAN"]["TYPE"]}, device: {device}')

    source = int(args.video) if args.video.isdecimal() else args.video
    capture = cv2.VideoCapture(source)
    writer = None
    frame_count = 0
    window = 'Tracking: Q / Esc to quit'
    try:
        if not capture.isOpened():
            raise RuntimeError(f'Cannot open video: {args.video}')
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError('Cannot read the first frame')
        box = args.bbox
        if box is None:
            print('Select the object, then press Enter or Space. Esc cancels.')
            box = cv2.selectROI(window, frame, fromCenter=False, showCrosshair=True)
            if box[2] == 0 or box[3] == 0:
                print('Selection cancelled.')
                return
        tracker.init(frame, box)

        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            fps = capture.get(cv2.CAP_PROP_FPS)
            if not np.isfinite(fps) or fps <= 0:
                fps = 30.0
            writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*'mp4v'),
                                     fps, (frame.shape[1], frame.shape[0]))
            if not writer.isOpened():
                raise RuntimeError(f'Cannot create output video: {args.output}')

        # Process every frame, including the first; never skip a warmup segment.
        while True:
            if frame_count == 0:
                label = f'{args.model}: initialized'
            else:
                start = perf_counter()
                box, score = tracker.track(frame)
                if device.type == 'cuda':
                    torch.cuda.synchronize(device)
                elapsed = perf_counter() - start
                label = f'{args.model} | score {score:.2f} | {1 / max(elapsed, 1e-9):.1f} FPS'
            x, y, width, height = [round(value) for value in box]
            cv2.rectangle(frame, (x, y), (x + width, y + height), (0, 255, 0), 2)
            cv2.putText(frame, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX,
                        0.65, (0, 255, 0), 2)
            if writer:
                writer.write(frame)
            frame_count += 1
            if not args.no_display:
                cv2.imshow(window, frame)
                if cv2.waitKey(1) & 0xFF in (27, ord('q')):
                    break
            if args.max_frames and frame_count >= args.max_frames:
                break
            ok, frame = capture.read()
            if not ok:
                break
        print(f'Processed {frame_count} frames.')
        if args.output:
            print(f'Saved: {args.output}')
    finally:
        capture.release()
        if writer:
            writer.release()
        if not args.no_display:
            cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
