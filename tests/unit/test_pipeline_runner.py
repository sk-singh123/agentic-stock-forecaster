"""
Tests the run_full_pipeline.py stage harness in isolation: does a failing
stage get caught and recorded without raising, and does a passing stage
report correctly? This is the one piece of genuinely new logic in that
script — everything else is calling already-tested engines from prior
phases, which don't need re-testing here.
"""

import importlib.util
import sys
from pathlib import Path


# scripts/ isn't a package (no __init__.py, by design — see Phase 3), so
# import the module directly from its file path rather than `import scripts.run_full_pipeline`.
_SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "run_full_pipeline.py"
_spec = importlib.util.spec_from_file_location("run_full_pipeline", _SCRIPT_PATH)
run_full_pipeline = importlib.util.module_from_spec(_spec)
sys.modules["run_full_pipeline"] = run_full_pipeline
_spec.loader.exec_module(run_full_pipeline)

run_stage = run_full_pipeline.run_stage
StageResult = run_full_pipeline.StageResult


def test_run_stage_records_success():
    result = run_stage("test_stage", lambda: "42 things done")
    assert result.ok is True
    assert result.name == "test_stage"
    assert result.detail == "42 things done"
    assert result.duration_s >= 0


def test_run_stage_catches_exceptions_without_raising():
    def _failing_stage():
        raise ValueError("simulated failure")

    result = run_stage("test_stage", _failing_stage)  # must NOT raise
    assert result.ok is False
    assert "ValueError" in result.detail
    assert "simulated failure" in result.detail


def test_run_stage_handles_none_return_as_generic_ok():
    result = run_stage("test_stage", lambda: None)
    assert result.ok is True
    assert result.detail == "ok"


def test_stage_result_defaults_to_ok_true():
    result = StageResult("unstarted")
    assert result.ok is True
    assert result.detail == ""