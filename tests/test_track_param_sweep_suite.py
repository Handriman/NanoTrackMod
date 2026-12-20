import json
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import yaml

from tools import run_track_param_sweep_suite as sweep


LABELS = ("baseline", "asym", "multiban2", "multiban_lite")


def make_manifest(tmp_path, overrides=None):
    tmp_path.mkdir(parents=True, exist_ok=True)
    dataset_root = tmp_path / "got10k"
    dataset_root.mkdir()
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump({
        "TRACK": {
            "PENALTY_K": 0.2,
            "WINDOW_INFLUENCE": 0.4,
            "LR": 0.5,
        },
        "CUDA": False,
    }), encoding="utf-8")
    models = []
    for label in LABELS:
        checkpoint = tmp_path / f"{label}.pth"
        checkpoint.write_bytes((label + " checkpoint").encode())
        models.append({
            "LABEL": label,
            "CONFIG": str(config_path),
            "CHECKPOINT": str(checkpoint),
            "GRID": {
                "PENALTY_K": [0.1, 0.2, 0.3],
                "WINDOW_INFLUENCE": [0.3, 0.4, 0.5],
                "LR": [0.4, 0.5, 0.6],
            },
            "FINE_DELTA": {
                "PENALTY_K": 0.025,
                "WINDOW_INFLUENCE": 0.025,
                "LR": 0.025,
            },
        })
    data = {
        "SWEEP": {
            "DATASET": "GOT-10k",
            "DATASET_ROOT": str(dataset_root),
            "REPORT_DIR": str(tmp_path / "suite"),
            "RESULTS_DIR": str(tmp_path / "suite" / "results"),
            "TRACKER_PREFIX": "test_sweep",
        },
        "MODELS": models,
    }
    if overrides:
        overrides(data)
    manifest_path = tmp_path / "manifest.yaml"
    manifest_path.write_text(
        yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return manifest_path


def successful_subprocess(reports_root, calls=None, metric=None):
    def run(command, **kwargs):
        tracker_name = command[command.index("--tracker_name") + 1]
        if calls is not None:
            calls.append(tracker_name)
        ao, sr, fps = metric(tracker_name) if metric else (0.7, 0.8, 90.123456789)
        report_path = reports_root / tracker_name / "performance.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps({
            tracker_name: {
                "overall": {"ao": ao, "sr": sr, "speed_fps": fps},
            },
        }), encoding="utf-8")
        return SimpleNamespace(returncode=0)
    return run


def test_manifest_validation_rejects_missing_ambiguous_and_out_of_bounds(tmp_path):
    manifest_path = make_manifest(tmp_path)
    suite = sweep.load_manifest(manifest_path)
    assert [model.label for model in suite.models] == list(LABELS)

    data = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    data["MODELS"][0]["CHECKPOINT"] = str(tmp_path / "missing*.pth")
    manifest_path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ValueError, match="explicit path"):
        sweep.load_manifest(manifest_path)

    manifest_path = make_manifest(tmp_path / "bounds", lambda data: (
        data["MODELS"][0]["FINE_DELTA"].__setitem__("PENALTY_K", 0.2)))
    with pytest.raises(ValueError, match="fine neighbour PENALTY_K"):
        sweep.load_manifest(manifest_path)


def test_candidate_budget_order_uniqueness_and_parameter_bounds(tmp_path):
    model = sweep.load_manifest(make_manifest(tmp_path)).models[0]
    initial = sweep.initial_candidates(model)
    center = {
        "penalty_k": 0.2,
        "window_influence": 0.4,
        "track_lr": 0.5,
    }
    candidates = initial + sweep.fine_candidates(model, center)
    assert len(candidates) == 34
    assert len({candidate.candidate_id for candidate in candidates}) == 34
    assert [candidate.order for candidate in candidates] == list(range(34))
    assert sum(candidate.stage == "reference" for candidate in candidates) == 1
    assert sum(candidate.stage == "coarse" for candidate in candidates) == 27
    assert sum(candidate.stage == "fine" for candidate in candidates) == 6
    for candidate in candidates:
        assert candidate.penalty_k > 0
        assert 0 <= candidate.window_influence <= 1
        assert candidate.track_lr > 0


def test_best_row_uses_ao_then_sr_then_stable_order():
    rows = [
        {"status": "success", "ao": 0.7, "sr": 0.8, "order": 4},
        {"status": "success", "ao": 0.7, "sr": 0.9, "order": 7},
        {"status": "success", "ao": 0.7, "sr": 0.9, "order": 2},
        {"status": "failed", "ao": 0.9, "sr": 0.9, "order": 1},
    ]
    assert sweep.best_row(rows)["order"] == 2


def test_mocked_run_persists_every_point_and_summarizes_four_models(
        tmp_path, monkeypatch):
    manifest_path = make_manifest(tmp_path)
    reports_root = tmp_path / "got_reports"
    monkeypatch.setattr(sweep, "GOT_REPORTS_ROOT", reports_root)
    monkeypatch.setattr(
        sweep.subprocess, "run", successful_subprocess(reports_root))
    original_persist = sweep.persist_suite
    with mock.patch.object(
            sweep, "persist_suite", wraps=original_persist) as persist:
        assert sweep.main([
            "--manifest", str(manifest_path), "--only", "baseline",
        ]) == 0
    assert persist.call_count >= 34
    summary = json.loads(
        (tmp_path / "suite" / "suite_summary.json").read_text(encoding="utf-8"))
    assert [item["label"] for item in summary["models"]] == list(LABELS)
    assert summary["models"][0]["status"] == "completed"
    assert summary["models"][0]["attempted"] == 34
    assert all(item["status"] == "pending" for item in summary["models"][1:])
    rows = list(__import__("csv").DictReader(
        (tmp_path / "suite" / "sweep_results.csv").open(encoding="utf-8")))
    assert len(rows) == 34
    assert rows[0]["ao"] == "0.7"
    assert rows[0]["fps"] == "90.123456789"


def test_resume_continues_after_an_interrupted_partial_run(tmp_path, monkeypatch):
    manifest_path = make_manifest(tmp_path)
    reports_root = tmp_path / "got_reports"
    monkeypatch.setattr(sweep, "GOT_REPORTS_ROOT", reports_root)
    calls = []
    success = successful_subprocess(reports_root, calls)

    def interrupt_fourth(command, **kwargs):
        if len(calls) == 3:
            raise KeyboardInterrupt
        return success(command, **kwargs)

    monkeypatch.setattr(sweep.subprocess, "run", interrupt_fourth)
    with pytest.raises(KeyboardInterrupt):
        sweep.main(["--manifest", str(manifest_path), "--only", "baseline"])
    progress = json.loads(
        (tmp_path / "suite" / "progress.json").read_text(encoding="utf-8"))
    assert len(progress["rows"]) == 3

    resumed_calls = []
    monkeypatch.setattr(
        sweep.subprocess, "run",
        successful_subprocess(reports_root, resumed_calls))
    assert sweep.main([
        "--manifest", str(manifest_path), "--only", "baseline", "--resume",
    ]) == 0
    progress = json.loads(
        (tmp_path / "suite" / "progress.json").read_text(encoding="utf-8"))
    assert len(progress["rows"]) == 34
    assert len(resumed_calls) == 31


def test_rerun_failed_retries_only_errors(tmp_path, monkeypatch):
    manifest_path = make_manifest(tmp_path)
    reports_root = tmp_path / "got_reports"
    monkeypatch.setattr(sweep, "GOT_REPORTS_ROOT", reports_root)
    calls = []
    success = successful_subprocess(reports_root, calls)

    def fail_one(command, **kwargs):
        tracker_name = command[command.index("--tracker_name") + 1]
        if "coarse_005" in tracker_name:
            calls.append(tracker_name)
            return SimpleNamespace(returncode=5)
        return success(command, **kwargs)

    monkeypatch.setattr(sweep.subprocess, "run", fail_one)
    assert sweep.main([
        "--manifest", str(manifest_path), "--only", "baseline",
    ]) == 1

    no_rerun_calls = []
    monkeypatch.setattr(
        sweep.subprocess, "run",
        successful_subprocess(reports_root, no_rerun_calls))
    assert sweep.main([
        "--manifest", str(manifest_path), "--only", "baseline", "--resume",
    ]) == 1
    assert no_rerun_calls == []

    rerun_calls = []
    monkeypatch.setattr(
        sweep.subprocess, "run",
        successful_subprocess(reports_root, rerun_calls))
    assert sweep.main([
        "--manifest", str(manifest_path), "--only", "baseline", "--resume",
        "--rerun-failed",
    ]) == 0
    assert len(rerun_calls) == 1
    progress = json.loads(
        (tmp_path / "suite" / "progress.json").read_text(encoding="utf-8"))
    retried = next(row for row in progress["rows"]
                   if row["candidate_id"] == "coarse_005")
    assert retried["status"] == "success"
    assert retried["attempts"] == 2


def test_resume_rejects_changed_manifest(tmp_path):
    manifest_path = make_manifest(tmp_path)
    suite = sweep.load_manifest(manifest_path)
    sweep._load_or_create_state(suite, resume=False, dry_run=False)
    manifest_path.write_text(
        manifest_path.read_text(encoding="utf-8") + "# changed\n",
        encoding="utf-8")
    changed_suite = sweep.load_manifest(manifest_path)
    with pytest.raises(ValueError, match="identity mismatch"):
        sweep._load_or_create_state(changed_suite, resume=True, dry_run=False)


def test_candidate_failure_continues_and_reference_failure_skips_model(
        tmp_path, monkeypatch):
    manifest_path = make_manifest(tmp_path)
    reports_root = tmp_path / "got_reports"
    monkeypatch.setattr(sweep, "GOT_REPORTS_ROOT", reports_root)
    calls = []
    success = successful_subprocess(reports_root, calls)

    def fail_selected(command, **kwargs):
        tracker_name = command[command.index("--tracker_name") + 1]
        if ("baseline" in tracker_name and "coarse_003" in tracker_name) or (
                "asym" in tracker_name and "_reference_" in tracker_name):
            calls.append(tracker_name)
            return SimpleNamespace(returncode=9)
        return success(command, **kwargs)

    monkeypatch.setattr(sweep.subprocess, "run", fail_selected)
    assert sweep.main([
        "--manifest", str(manifest_path),
        "--only", "baseline", "--only", "asym", "--only", "multiban2",
    ]) == 1
    summary = json.loads(
        (tmp_path / "suite" / "suite_summary.json").read_text(encoding="utf-8"))
    by_label = {item["label"]: item for item in summary["models"]}
    assert by_label["baseline"]["status"] == "completed_with_failures"
    assert by_label["baseline"]["attempted"] == 34
    assert by_label["asym"]["status"] == "skipped_reference"
    assert by_label["asym"]["attempted"] == 1
    assert by_label["asym"]["skipped"] == 33
    assert by_label["multiban2"]["status"] == "completed"
    assert len(calls) == 69
