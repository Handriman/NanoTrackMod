"""Recover saved fusion/alpha parameter trajectories from epoch checkpoints."""
import argparse
from pathlib import Path
import torch
from common import sha256, write_csv, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoints', type=Path, nargs='+')
    p.add_argument('--model-id', required=True)
    p.add_argument('--run-id', required=True)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    a.output.mkdir(parents=True)
    rows = []
    epochs = set()
    for path in a.checkpoints:
        checkpoint_id = sha256(path)
        blob = torch.load(path, map_location='cpu', weights_only=False)
        state = blob.get('state_dict', blob)
        state = {key.removeprefix('module.'): value for key, value in state.items()}
        epoch = blob.get('epoch')
        if epoch is None:
            raise ValueError('Checkpoint has no epoch metadata: ' + str(path))
        epoch = int(epoch)
        if epoch in epochs:
            raise ValueError('Repeated checkpoint epoch ' + str(epoch))
        epochs.add(epoch)
        found = False
        for name in ('ban_head.cls_fusion_logits', 'ban_head.loc_fusion_logits',
                     'neck.scale_logits'):
            if name in state:
                values = state[name].detach().float().reshape(-1).softmax(0)
                for index, value in enumerate(values):
                    rows.append({'model_id': a.model_id, 'checkpoint_id': checkpoint_id,
                        'run_id': a.run_id, 'epoch': epoch, 'parameter': name,
                        'index': index, 'value': float(value), 'transform': 'softmax',
                        'checkpoint_path': str(path)})
                found = True
        for name in ('backbone.mod8.alpha', 'backbone.mod9.alpha'):
            if name in state:
                for index, value in enumerate(state[name].detach().float().reshape(-1)):
                    rows.append({'model_id': a.model_id, 'checkpoint_id': checkpoint_id,
                        'run_id': a.run_id, 'epoch': epoch, 'parameter': name,
                        'index': index, 'value': float(value), 'transform': 'raw',
                        'checkpoint_path': str(path)})
                found = True
        if not found:
            raise ValueError('No tracked fusion or modulation parameters in ' + str(path))
    write_csv(a.output / 'checkpoint_trajectory.csv',
              sorted(rows, key=lambda r: (r['epoch'], r['parameter'], r['index'])))
    write_json(a.output / 'manifest.json', {'model_id': a.model_id, 'run_id': a.run_id,
        'config': str(a.config), 'config_sha256': sha256(a.config),
        'epochs': sorted(epochs), 'checkpoint_count': len(a.checkpoints),
        'note': 'Only provided checkpoints are represented; missing epochs remain unknown'})


if __name__ == '__main__':
    main()
