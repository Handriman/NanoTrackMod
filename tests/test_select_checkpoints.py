import tempfile
import unittest
from pathlib import Path

import yaml

from tools import select_checkpoints as selection


class SelectCheckpointsTests(unittest.TestCase):
    def test_parse_named_path_and_label(self):
        label, path = selection.parse_named_path('baseline=models/config/base.yaml')
        self.assertEqual(label, 'baseline')
        self.assertEqual(path, Path('models/config/base.yaml'))
        label, path = selection.parse_named_path('models/config/base.yaml')
        self.assertIsNone(label)
        self.assertEqual(selection.config_label(label, path), 'base')

    def test_coarse_and_fine_epoch_grids(self):
        self.assertEqual(selection.coarse_epochs(20, 60, 5),
                         [20, 25, 30, 35, 40, 45, 50, 55, 60])
        self.assertEqual(selection.fine_epochs(20, 60, 20, 5),
                         [20, 21, 22, 23, 24, 25])
        self.assertEqual(selection.fine_epochs(20, 60, 58, 5),
                         [53, 54, 55, 56, 57, 58, 59, 60])

    def test_best_row_prefers_earlier_epoch_on_equal_ao(self):
        rows = [
            {'epoch': 35, 'ao': 0.7000},
            {'epoch': 30, 'ao': 0.7000},
            {'epoch': 40, 'ao': 0.6999},
        ]
        self.assertEqual(selection.best_row(rows)['epoch'], 30)

    def test_snapshot_override_and_config_metadata(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            config_path = root / 'experiment.yaml'
            config_path.write_text(yaml.safe_dump({
                'BACKBONE': {'TYPE': 'backbone'},
                'ADJUST': {'TYPE': 'adjust'},
                'BAN': {'TYPE': 'MultiBAN'},
                'TRACK': {'PENALTY_K': 0.1, 'WINDOW_INFLUENCE': 0.4, 'LR': 0.5},
                'TRAIN': {'EPOCH': 60, 'SNAPSHOT_DIR': str(root / 'from_config')},
                'DATASET': {'GOT10K': {'FRAME_RANGE': 100}},
            }), encoding='utf-8')
            snapshot_dir = root / 'actual_snapshots'
            experiment = selection.load_experiments(
                ['demo={}'.format(config_path)],
                ['demo={}'.format(snapshot_dir)],
            )[0]
            self.assertEqual(experiment.snapshot_dir, snapshot_dir.resolve())
            metadata = selection.experiment_metadata(experiment)
            self.assertEqual(metadata['head'], 'MultiBAN')
            self.assertEqual(metadata['fusion_mode'], 'learned')
            self.assertEqual(metadata['frame_range'], 100)

    def test_checkpoint_discovery_ignores_other_files(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            for name in ('checkpoint_e20.pth', 'checkpoint_e59.pth', 'notes.txt'):
                (root / name).touch()
            self.assertEqual(selection.existing_checkpoint_epochs(root), {20, 59})


if __name__ == '__main__':
    unittest.main()
