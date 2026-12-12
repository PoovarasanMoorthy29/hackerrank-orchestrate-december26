"""Phase 8 tests: progress visibility, checkpointing, resume, trace recovery, retry/quota, and Ctrl+C."""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import httpx2
import pytest
from google.genai import errors as genai_errors

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import main as cli_main
from main import build_resume_command, run_pipeline
from src.agent import (
    CampaignAgent,
    GeminiAuthenticationError,
    GeminiDailyQuotaError,
    GeminiNetworkTimeoutError,
    GeminiRateLimitError,
    SynthesisOutput,
    SynthesizedComparison,
    SynthesizedEvidenceRef,
    _call_with_retry,
    classify_gemini_error,
)
from src.checkpoint import CheckpointStore
from src.config import get_config
from src.data_store import DataStore
from src.validator import OUTPUT_CSV_HEADER, validate_output_csv


@pytest.fixture(scope="module")
def store() -> DataStore:
    return DataStore.from_config(get_config(validate=True))


class _DeterministicStubSynthesis:
    """Offline synthesis stub supporting per-case delays, interruptions, and quota errors."""

    def __init__(
        self,
        delay_by_case: dict[str, float] | None = None,
        raise_by_case: dict[str, BaseException] | None = None,
    ) -> None:
        self.delay_by_case = dict(delay_by_case or {})
        self.raise_by_case = dict(raise_by_case or {})
        self.synth_calls: list[str] = []

    def synthesize(
        self, case_id: str, evidence_packet: dict[str, Any], is_complex: bool = False
    ) -> SynthesisOutput:
        self.synth_calls.append(case_id)
        delay = self.delay_by_case.get(case_id, 0.0)
        if delay > 0:
            time.sleep(delay)
        if case_id in self.raise_by_case:
            raise self.raise_by_case[case_id]
        return self._valid_output(case_id, evidence_packet)

    def repair(
        self,
        case_id: str,
        evidence_packet: dict[str, Any],
        previous_output: SynthesisOutput,
        validation_errors: tuple[str, ...],
        is_complex: bool = False,
    ) -> SynthesisOutput:
        return self._valid_output(case_id, evidence_packet)

    def _valid_output(self, case_id: str, packet: dict[str, Any]) -> SynthesisOutput:
        comps: list[SynthesizedComparison] = []
        for ab in packet.get("ab_comparisons", []):
            comps.append(
                SynthesizedComparison(
                    status="analyzed",
                    comparison_id=ab["comparison_id"],
                    arms=[a["arm_id"] for a in ab["arms"]],
                    varied=["creative"],
                    held_fixed=["audience", "placement"],
                    finding="Arm metrics computed from settled reports.",
                )
            )
        if packet.get("test_feasibilities"):
            comps.append(
                SynthesizedComparison(
                    status="proposed",
                    comparison_id=None,
                    arms=["Control", "Treatment"],
                    varied=["copy"],
                    held_fixed=["audience", "placement"],
                    decision_rule="Switch if CPO improves within secondary limit.",
                )
            )
        refs = [SynthesizedEvidenceRef(source_id=case_id, detail="Request parameters")]
        for sc in packet.get("scopes", []):
            if sc.get("eligible") is True:
                refs.append(
                    SynthesizedEvidenceRef(source_id=sc["scope_id"], detail="Eligible scope")
                )
        return SynthesisOutput(
            creative_recommendations=[],
            comparisons=comps,
            evidence_refs=refs,
            rationale=(
                f"Allocated budget in USD for {case_id} with $0 unallocated balance; "
                "primary outcome and secondary rate metrics meet limits."
            ),
        )


# --- 1. Progress Reporting & Heartbeat Tests ---


def test_progress_reporting_single_worker_and_heartbeat(
    store: DataStore, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    agent = CampaignAgent(
        store=store,
        synthesis_backend=_DeterministicStubSynthesis(delay_by_case={"case_02": 0.14}),
        traces_dir=tmp_path / "traces",
    )
    out_csv = tmp_path / "out.csv"
    cp_path = tmp_path / "cp.jsonl"
    usage_md = tmp_path / "usage.md"

    run_pipeline(
        mode="sample",
        output_path=out_csv,
        usage_report_path=usage_md,
        checkpoint_path=cp_path,
        limit=3,
        workers=1,
        agent=agent,
        heartbeat_interval_sec=0.04,
    )

    out = capsys.readouterr().out
    assert "[INIT] mode=sample | total=3 | completed=0 | remaining=3" in out
    assert "[1/3] START case_01" in out
    assert "[1/3] COMPLETED case_01" in out
    assert "seconds" in out
    assert "[HEARTBEAT] case_02 still running" in out
    assert "[3/3] COMPLETED case_03" in out
    assert "100.0%" in out
    assert "ok=3 warn=0 fail=0" in out


def test_progress_reporting_multi_worker_never_leaks_credentials(
    store: DataStore,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_secret = "AIzaSyTestSecretKeyNeverPrint1234567890"
    monkeypatch.setenv("GEMINI_API_KEY", fake_secret)

    agent = CampaignAgent(
        store=store,
        synthesis_backend=_DeterministicStubSynthesis(
            raise_by_case={"case_02": RuntimeError(f"boom with key={fake_secret}")}
        ),
        traces_dir=tmp_path / "traces",
    )
    out_csv = tmp_path / "out.csv"
    cp_path = tmp_path / "cp.jsonl"

    with pytest.raises(RuntimeError):
        run_pipeline(
            mode="sample",
            output_path=out_csv,
            checkpoint_path=cp_path,
            limit=3,
            workers=2,
            agent=agent,
        )

    out = capsys.readouterr().out
    assert fake_secret not in out
    assert "[REDACTED]" in out
    assert "FAILED case_02" in out
    assert "fail=1" in out
    assert not out_csv.exists()


# --- 2 & 4. Checkpoint Persistence, fsync, Duplicate Prevention, Partial & Atomic Final CSV ---


def test_checkpoint_persistence_fsync_partial_and_duplicate_prevention(
    store: DataStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fsync_calls: list[int] = []
    real_fsync = os.fsync

    def _spy_fsync(fd: int) -> None:
        fsync_calls.append(fd)
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", _spy_fsync)

    agent = CampaignAgent(
        store=store,
        synthesis_backend=_DeterministicStubSynthesis(),
        traces_dir=tmp_path / "traces",
    )
    ordered_ids = ["case_01", "case_02", "case_03"]
    cp_path = tmp_path / "cp.jsonl"
    partial_csv = tmp_path / "out.partial.csv"
    cp_store = CheckpointStore(cp_path, partial_csv, ordered_ids)
    cp_store.initialize_fresh()

    res1 = agent.run_case("case_01")
    res2 = agent.run_case("case_02")
    assert cp_store.save_case_result(res1) is True
    # Duplicate save of case_01 must be rejected
    assert cp_store.save_case_result(res1) is False
    assert cp_store.save_case_result(res2) is True

    lines = [ln for ln in cp_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 2
    assert len(fsync_calls) >= 4
    assert partial_csv.is_file()

    with partial_csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["case_id"] for r in rows] == ["case_01", "case_02"]

    # Attempting to write final CSV before all 3 cases finish must fail
    final_csv = tmp_path / "final.csv"
    with pytest.raises(RuntimeError, match="incomplete"):
        cp_store.write_final_csv_atomic(final_csv, store)
    assert not final_csv.exists()

    res3 = agent.run_case("case_03")
    assert cp_store.save_case_result(res3) is True
    cp_store.write_final_csv_atomic(final_csv, store)
    assert validate_output_csv(final_csv, store, ordered_ids).is_valid is True


# --- 3 & 5. Resume After Simulated Interruption & Invalid Checkpoint Rejection ---


def test_resume_after_interruption_and_invalid_checkpoint_rejection(
    store: DataStore, tmp_path: Path
) -> None:
    out_csv = tmp_path / "resumed.csv"
    partial_csv = tmp_path / "resumed.partial.csv"
    cp_path = tmp_path / "resumed.checkpoint.jsonl"
    usage_md = tmp_path / "usage.md"
    traces_dir = tmp_path / "traces"

    # Run 1: fail on case_04 out of 5 cases
    stub1 = _DeterministicStubSynthesis(
        raise_by_case={"case_04": GeminiDailyQuotaError(429, {"error": {"message": "RequestsPerDay"}}, None)}
    )
    agent1 = CampaignAgent(store=store, synthesis_backend=stub1, traces_dir=traces_dir)
    with pytest.raises(GeminiDailyQuotaError):
        run_pipeline(
            mode="sample",
            output_path=out_csv,
            usage_report_path=usage_md,
            checkpoint_path=cp_path,
            limit=5,
            workers=1,
            agent=agent1,
        )

    assert not out_csv.exists()
    assert partial_csv.is_file()
    with partial_csv.open("r", encoding="utf-8", newline="") as f:
        partial_rows = list(csv.DictReader(f))
    assert [r["case_id"] for r in partial_rows] == ["case_01", "case_02", "case_03"]

    # Inject corrupt/invalid/duplicate entries into checkpoint JSONL + tamper case_02
    raw_lines = [ln for ln in cp_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(raw_lines) == 3
    case2_payload = json.loads(raw_lines[1])
    case2_payload["output_row"]["unallocated_budget_usd"] = 999999  # violates budget
    bad_unknown = json.loads(raw_lines[0])
    bad_unknown["case_id"] = "case_999999"
    bad_invalid_flag = json.loads(raw_lines[0])
    bad_invalid_flag["validation"]["is_valid"] = False

    cp_path.write_text(
        "\n".join(
            [
                raw_lines[0],
                raw_lines[0],  # duplicate case_01
                "{not valid json",
                json.dumps(case2_payload),
                json.dumps(bad_unknown),
                json.dumps(bad_invalid_flag),
                raw_lines[2],
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # Remove case_02 trace so case_02 must be re-executed after checkpoint rejection
    (traces_dir / "case_02.json").unlink(missing_ok=True)

    # Run 2: resume; case_01 and case_03 should be skipped, case_02, case_04, case_05 must run
    stub2 = _DeterministicStubSynthesis()
    agent2 = CampaignAgent(store=store, synthesis_backend=stub2, traces_dir=traces_dir)
    written, results = run_pipeline(
        mode="sample",
        output_path=out_csv,
        usage_report_path=usage_md,
        checkpoint_path=cp_path,
        limit=5,
        workers=1,
        agent=agent2,
        resume=True,
    )

    assert written == out_csv
    assert stub2.synth_calls == ["case_02", "case_04", "case_05"]
    assert [r.case_id for r in results] == ["case_01", "case_02", "case_03", "case_04", "case_05"]
    assert validate_output_csv(
        out_csv, store, ["case_01", "case_02", "case_03", "case_04", "case_05"]
    ).is_valid


# --- 6. Valid Trace Recovery (and Rejection of Old/Invalid/Other-Split Traces) ---


def test_valid_trace_recovery_and_invalid_trace_rejection(
    store: DataStore, tmp_path: Path
) -> None:
    traces_dir = tmp_path / "traces"
    prep_agent = CampaignAgent(
        store=store,
        synthesis_backend=_DeterministicStubSynthesis(),
        traces_dir=traces_dir,
    )
    # Generate valid traces for case_01, case_02, case_03, and a scored-only case case_36
    for cid in ("case_01", "case_02", "case_03", "case_36"):
        prep_agent.run_case(cid)

    # Tamper case_02 trace: validation.is_valid=True, but invalid allocations/budget
    p2 = traces_dir / "case_02.json"
    d2 = json.loads(p2.read_text(encoding="utf-8"))
    d2["output_row"]["unallocated_budget_usd"] = 123456
    p2.write_text(json.dumps(d2), encoding="utf-8")

    # Tamper case_03 trace: validation.is_valid=False
    p3 = traces_dir / "case_03.json"
    d3 = json.loads(p3.read_text(encoding="utf-8"))
    d3["validation"]["is_valid"] = False
    p3.write_text(json.dumps(d3), encoding="utf-8")

    # Corrupt JSON trace for case_04
    (traces_dir / "case_04.json").write_text("{corrupt", encoding="utf-8")

    out_csv = tmp_path / "trace_resume.csv"
    cp_path = tmp_path / "trace_resume.jsonl"
    usage_md = tmp_path / "usage.md"

    resume_stub = _DeterministicStubSynthesis()
    resume_agent = CampaignAgent(
        store=store,
        synthesis_backend=resume_stub,
        traces_dir=traces_dir,
    )

    _, results = run_pipeline(
        mode="sample",
        output_path=out_csv,
        usage_report_path=usage_md,
        checkpoint_path=cp_path,
        limit=4,
        workers=1,
        agent=resume_agent,
        resume=True,
    )

    # case_01 recovered from valid trace; case_02, case_03, case_04 rejected & re-run; case_36 ignored
    assert resume_stub.synth_calls == ["case_02", "case_03", "case_04"]
    assert [r.case_id for r in results] == ["case_01", "case_02", "case_03", "case_04"]
    assert validate_output_csv(out_csv, store, ["case_01", "case_02", "case_03", "case_04"]).is_valid

    cp_lines = [json.loads(ln) for ln in cp_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert [c["case_id"] for c in cp_lines] == ["case_01", "case_02", "case_03", "case_04"]
    assert cp_lines[0]["recovered_from_trace"] is True
    assert cp_lines[1]["recovered_from_trace"] is False


# --- 7. Gemini Error Classification, Daily Quota Fast-Fail, Long Delay, & Worker Stop ---


def test_call_with_retry_error_classification_and_fast_fail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("time.sleep", lambda _s: None)
    monkeypatch.setattr("src.agent._COOLDOWN_UNTIL", 0.0)

    # Daily quota fails fast in 1 attempt
    attempts = {"n": 0}

    def daily_quota() -> str:
        attempts["n"] += 1
        raise genai_errors.APIError(
            429,
            {
                "error": {
                    "message": "Quota exceeded for quota_metric: generativelanguage.googleapis.com/generate_requests_per_model_per_day (RequestsPerDay)"
                }
            },
            None,
        )

    with pytest.raises(GeminiDailyQuotaError):
        _call_with_retry(daily_quota, max_attempts=5, base_delay_sec=0.01)
    assert attempts["n"] == 1

    # Extremely long server retryDelay fails fast without waiting
    attempts["n"] = 0

    def huge_delay() -> str:
        attempts["n"] += 1
        raise genai_errors.APIError(
            429,
            {"error": {"message": "Rate limit exceeded. Please retry in 3600s."}},
            None,
        )

    with pytest.raises(GeminiDailyQuotaError):
        _call_with_retry(huge_delay, max_attempts=5, base_delay_sec=0.01, max_server_retry_delay_sec=120.0)
    assert attempts["n"] == 1

    # Auth error raises GeminiAuthenticationError (subclass of APIError) in 1 attempt
    attempts["n"] = 0

    def auth_fail() -> str:
        attempts["n"] += 1
        raise genai_errors.APIError(401, {"error": {"message": "UNAUTHENTICATED"}}, None)

    with pytest.raises(GeminiAuthenticationError):
        _call_with_retry(auth_fail, max_attempts=5, base_delay_sec=0.01)
    assert attempts["n"] == 1

    # Temporary rate limit retries max_attempts times then raises GeminiRateLimitError
    attempts["n"] = 0

    def rpm_limit() -> str:
        attempts["n"] += 1
        raise genai_errors.APIError(
            429, {"error": {"message": "Resource exhausted. Please retry in 2s."}}, None
        )

    with pytest.raises(GeminiRateLimitError):
        _call_with_retry(rpm_limit, max_attempts=3, base_delay_sec=0.01)
    assert attempts["n"] == 3

    # Network timeout (httpx2.ReadTimeout) retries then raises GeminiNetworkTimeoutError
    attempts["n"] = 0

    def net_timeout() -> str:
        attempts["n"] += 1
        raise httpx2.ReadTimeout("timed out")

    with pytest.raises(GeminiNetworkTimeoutError):
        _call_with_retry(net_timeout, max_attempts=3, base_delay_sec=0.01)
    assert attempts["n"] == 3

    kind, _ = classify_gemini_error(httpx2.ConnectError("connect failed"))
    assert kind == "network_timeout"


def test_quota_failure_stops_scheduling_and_prints_resume_guidance(
    store: DataStore, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    stub = _DeterministicStubSynthesis(
        raise_by_case={
            "case_02": GeminiDailyQuotaError(429, {"error": {"message": "RequestsPerDay exceeded"}}, None)
        }
    )
    agent = CampaignAgent(store=store, synthesis_backend=stub, traces_dir=tmp_path / "traces")
    out_csv = tmp_path / "quota.csv"
    cp_path = tmp_path / "quota.jsonl"

    with pytest.raises(GeminiDailyQuotaError):
        run_pipeline(
            mode="sample",
            output_path=out_csv,
            checkpoint_path=cp_path,
            limit=6,
            workers=1,
            model="gemini-3.5-flash-lite",
            agent=agent,
        )

    out = capsys.readouterr().out
    assert stub.synth_calls == ["case_01", "case_02"]  # Stopped immediately; case_03..06 not scheduled
    assert not out_csv.exists()
    assert (tmp_path / "quota.partial.csv").is_file()
    assert "Stopped scheduling new cases" in out
    assert "--resume" in out
    assert "Preserved 1/6 completed case(s)" in out


# --- 8. Graceful Ctrl+C Interruption (Exit Code 130) ---


def test_graceful_ctrl_c_saves_checkpoints_and_exits_130(
    store: DataStore,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    stub = _DeterministicStubSynthesis(
        raise_by_case={"case_03": KeyboardInterrupt()}
    )
    agent = CampaignAgent(store=store, synthesis_backend=stub, traces_dir=tmp_path / "traces")
    out_csv = tmp_path / "ctrlc.csv"
    cp_path = tmp_path / "ctrlc.jsonl"

    monkeypatch.setattr(
        cli_main.CampaignAgent,
        "from_env",
        classmethod(lambda cls, **kwargs: agent),
    )

    exit_code = cli_main.main(
        [
            "--mode",
            "sample",
            "--output",
            str(out_csv),
            "--checkpoint",
            str(cp_path),
            "--limit",
            "5",
            "--workers",
            "1",
            "--model",
            "gemini-3.5-flash-lite",
        ]
    )

    out = capsys.readouterr().out
    assert exit_code == 130
    assert not out_csv.exists()
    with (tmp_path / "ctrlc.partial.csv").open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["case_id"] for r in rows] == ["case_01", "case_02"]
    assert "Saved 2/5 completed case(s)" in out
    assert "Remaining: 3" in out
    assert "--resume" in out


# --- 9 & 10. Multi-Worker Final CSV Ordering & Output Schema Validation ---


def test_multi_worker_out_of_order_completion_preserves_original_csv_ordering(
    store: DataStore, tmp_path: Path
) -> None:
    # Make earlier cases slower than later cases so threads finish in reverse order
    delays = {
        "case_01": 0.12,
        "case_02": 0.08,
        "case_03": 0.04,
        "case_04": 0.0,
    }
    agent = CampaignAgent(
        store=store,
        synthesis_backend=_DeterministicStubSynthesis(delay_by_case=delays),
        traces_dir=tmp_path / "traces",
    )
    out_csv = tmp_path / "ordered.csv"
    cp_path = tmp_path / "ordered.jsonl"
    usage_md = tmp_path / "usage.md"

    written, results = run_pipeline(
        mode="sample",
        output_path=out_csv,
        usage_report_path=usage_md,
        checkpoint_path=cp_path,
        limit=4,
        workers=4,
        agent=agent,
    )

    assert written == out_csv
    expected_order = ["case_01", "case_02", "case_03", "case_04"]
    assert [r.case_id for r in results] == expected_order

    with out_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == OUTPUT_CSV_HEADER
        csv_ids = [r["case_id"] for r in reader]
    assert csv_ids == expected_order
    assert validate_output_csv(out_csv, store, expected_order).is_valid is True


def test_build_resume_command_matches_expected_cli_format() -> None:
    cmd = build_resume_command(
        mode="scored",
        model="gemini-3.5-flash-lite",
        workers=1,
    )
    assert (
        cmd
        == "PYTHONPATH=code .venv/bin/python -u code/main.py --mode scored --model gemini-3.5-flash-lite --workers 1 --resume"
    )


def test_multi_worker_quota_stop_and_resume(
    store: DataStore, tmp_path: Path
) -> None:
    stub = _DeterministicStubSynthesis(
        delay_by_case={"case_01": 0.0, "case_02": 0.05, "case_03": 0.1},
        raise_by_case={
            "case_02": GeminiDailyQuotaError(429, {"error": {"message": "PerDay quota hit"}}, None)
        },
    )
    agent = CampaignAgent(store=store, synthesis_backend=stub, traces_dir=tmp_path / "traces")
    out_csv = tmp_path / "mw_quota.csv"
    cp_path = tmp_path / "mw_quota.jsonl"
    usage_md = tmp_path / "usage.md"

    with pytest.raises(GeminiDailyQuotaError):
        run_pipeline(
            mode="sample",
            output_path=out_csv,
            usage_report_path=usage_md,
            checkpoint_path=cp_path,
            limit=8,
            workers=2,
            agent=agent,
        )

    assert not out_csv.exists()
    # Must stop scheduling new cases early rather than running all 8
    assert len(stub.synth_calls) < 8

    stub2 = _DeterministicStubSynthesis()
    agent2 = CampaignAgent(store=store, synthesis_backend=stub2, traces_dir=tmp_path / "traces")
    _, results = run_pipeline(
        mode="sample",
        output_path=out_csv,
        usage_report_path=usage_md,
        checkpoint_path=cp_path,
        limit=8,
        workers=2,
        agent=agent2,
        resume=True,
    )
    assert len(results) == 8
    assert validate_output_csv(
        out_csv, store, [r.case_id for r in results]
    ).is_valid


def test_existing_scored_traces_recovery_validation_offline(
    store: DataStore, tmp_path: Path
) -> None:
    cfg = get_config(validate=True)
    scored_ids = [r.case_id for r in store.get_scored_requests()]
    cp_store = CheckpointStore(
        checkpoint_path=tmp_path / "scored_cp.jsonl",
        partial_csv_path=tmp_path / "scored_partial.csv",
        ordered_case_ids=scored_ids,
    )
    report = cp_store.load_and_recover(store=store, traces_dir=cfg.traces_dir)
    assert report.recovered_from_traces > 0
    assert report.rejected_traces == 0
    assert report.total_valid_completed == report.recovered_from_traces
    # Sample-only case_01 must not leak into scored checkpoint
    assert "case_01" not in cp_store.completed_ids
    assert (tmp_path / "scored_partial.csv").is_file()

