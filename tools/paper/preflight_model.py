"""Check checkpoint completeness and tracker output contract before a suite run."""
import argparse
from pathlib import Path

from common import load_model, sha256, write_json


def main():
    import torch
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--device', default='cpu')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(2026)
    model, cfg, metadata = load_model(a.config, a.checkpoint, a.device)
    unused = [key for key in metadata['unused_checkpoint_keys']
              if not key.endswith('num_batches_tracked')]
    if unused:
        raise ValueError('Checkpoint/config mismatch: unused model tensors: ' + ', '.join(unused))
    if cfg.TRACK.TYPE != 'NanoTracker':
        raise ValueError('Paper collectors require the NanoTracker contract')
    z = torch.rand(1, 3, cfg.TRACK.EXEMPLAR_SIZE, cfg.TRACK.EXEMPLAR_SIZE, device=a.device) * 255
    x = torch.rand(1, 3, cfg.TRACK.INSTANCE_SIZE, cfg.TRACK.INSTANCE_SIZE, device=a.device) * 255
    expected = {'cls': (1, 2, cfg.TRACK.OUTPUT_SIZE, cfg.TRACK.OUTPUT_SIZE),
                'loc': (1, 4, cfg.TRACK.OUTPUT_SIZE, cfg.TRACK.OUTPUT_SIZE)}
    with torch.inference_mode():
        for _ in range(2):
            model.template(z)
            output = model.track(x)
            for key, shape in expected.items():
                if tuple(output[key].shape) != shape:
                    raise ValueError('{} shape {} differs from {}'.format(key, output[key].shape, shape))
                if not torch.isfinite(output[key]).all():
                    raise ValueError('Non-finite ' + key)
            if (output['loc'] < 0).any():
                raise ValueError('Tracker requires nonnegative box distances')
    write_json(a.output / 'preflight.json', {
        'checkpoint_sha256': sha256(a.checkpoint), 'config_sha256': sha256(a.config),
        'backbone': cfg.BACKBONE.TYPE, 'head': cfg.BAN.TYPE,
        'template_conditioned': bool(getattr(model.backbone, 'is_template_conditioned', False)),
        'output_shapes': {k: list(v) for k, v in expected.items()}, 'metadata': metadata,
        'note': 'Synthetic contract check; dataset accuracy and ONNX parity are separate steps.'})


if __name__ == '__main__':
    main()
