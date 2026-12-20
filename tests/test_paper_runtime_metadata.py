"""Runtime setup regressions without loading models or GPU backends."""
from types import SimpleNamespace
import sys

import pytest

from tools.paper import common


def test_ort_graphs_have_distinct_absolute_profile_prefixes(tmp_path):
    ort = SimpleNamespace(SessionOptions=SimpleNamespace,
                          GraphOptimizationLevel=SimpleNamespace(ORT_ENABLE_ALL=99))
    options = [common.ort_session_options(ort, 2, tmp_path / (name + '_ort'))
               for name in ('template', 'prediction', 'search')]
    prefixes = [o.profile_file_prefix for o in options]
    assert len(set(prefixes)) == 3
    assert prefixes == [str(tmp_path / (name + '_ort'))
                        for name in ('template', 'prediction', 'search')]
    assert all(o.enable_profiling and o.intra_op_num_threads == 2 and
               o.graph_optimization_level == 99 for o in options)


def test_ort_long_benchmarks_do_not_collect_profile_events_by_default():
    ort = SimpleNamespace(SessionOptions=SimpleNamespace,
                          GraphOptimizationLevel=SimpleNamespace(ORT_ENABLE_ALL=99))
    options = common.ort_session_options(ort, 1, None)
    assert options.enable_profiling is False
    assert not hasattr(options, 'profile_file_prefix')


def test_tensorrt_package_directory_is_appended_not_prepended(tmp_path, monkeypatch):
    original = list(sys.path)
    monkeypatch.setattr(sys, 'path', list(original))
    package = SimpleNamespace(__version__='test')
    monkeypatch.setattr(common.importlib, 'import_module', lambda name: package)
    assert common.import_tensorrt(tmp_path) is package
    assert sys.path[:len(original)] == original
    assert sys.path[-1] == str(tmp_path)
    common.import_tensorrt(tmp_path)
    assert sys.path.count(str(tmp_path)) == 1


def test_missing_bindings_explain_difference_from_trtexec(monkeypatch):
    def missing(name):
        raise ModuleNotFoundError("No module named 'tensorrt'", name='tensorrt')
    monkeypatch.setattr(common.importlib, 'import_module', missing)
    with pytest.raises(RuntimeError, match='trtexec is a separate executable'):
        common.import_tensorrt()


def test_missing_binding_dependency_is_not_reported_as_missing_package(monkeypatch):
    def missing(name):
        raise ModuleNotFoundError("No module named 'tensorrt_bindings'", name='tensorrt_bindings')
    monkeypatch.setattr(common.importlib, 'import_module', missing)
    with pytest.raises(RuntimeError, match='dependency tensorrt_bindings is missing'):
        common.import_tensorrt()


def test_missing_binding_directory_is_rejected(tmp_path):
    with pytest.raises(FileNotFoundError):
        common.import_tensorrt(tmp_path / 'missing')
