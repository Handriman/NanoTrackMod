"""Test hidden-label handling and submission structure without model inference."""
import zipfile

import pytest

from tools.paper.run_got10k_test import package, sequence_input, sequences


def test_test_sequence_only_needs_initial_groundtruth(tmp_path):
    seq = tmp_path / 'GOT-10k_Test_000001'
    seq.mkdir()
    (seq / 'groundtruth.txt').write_text('10,20,30,40\n')
    (seq / '00000001.jpg').touch()
    (seq / '00000002.jpg').touch()
    initial, frames = sequence_input(seq)
    assert initial == [10, 20, 30, 40]
    assert len(frames) == 2
    assert sequences(tmp_path) == [seq]
    (tmp_path / 'list.txt').write_text('GOT-10k_Test_000002\n')
    with pytest.raises(ValueError, match='list.txt'):
        sequences(tmp_path)


def test_archive_has_sequence_root_and_all_repetitions(tmp_path):
    folder = tmp_path / 'results'
    seq = 'GOT-10k_Test_000001'
    (folder / seq).mkdir(parents=True)
    for repeat in range(1, 4):
        (folder / seq / (seq + '_%03d.txt' % repeat)).write_text('0,0,10,10\n')
    with pytest.raises(ValueError, match='Incomplete'):
        package(folder, tmp_path / 'bad.zip', [seq], 3)
    assert not (tmp_path / 'bad.zip').exists()
    (folder / seq / (seq + '_time.txt')).write_text('.1,.1,.1\n')
    archive = tmp_path / 'submission.zip'
    package(folder, archive, [seq], 3)
    with zipfile.ZipFile(archive) as stream:
        assert len(stream.namelist()) == 4
        assert all(name.startswith(seq + '/') for name in stream.namelist())
        assert stream.testzip() is None
    with pytest.raises(FileExistsError):
        package(folder, archive, [seq], 3)
