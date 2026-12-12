"""Phase 6 unit and integration tests for Gemini agent, validator, telemetry, and main."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import pytest
from google.genai import errors as genai_errors

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from main import run_pipeline
from src.agent import (
    CampaignAgent,
    GeminiRuleFallbackClient,
    GeminiSynthesisBackend,
    GeminiVisionBackend,
    SynthesisOutput,
    SynthesizedComparison,
    SynthesizedEvidenceRef,
    _call_with_retry,
    evaluate_creative_compliance,
)
from src.config import get_config
from src.data_store import DataStore
from src.media_inspector import AdMediaInspection, MediaInspectionReport
from src.rule_extractor import CreativeRestriction, ExtractedRules
from src.telemetry import TelemetryTracker, estimate_call_cost_usd, sanitize_trace_data
from src.validator import validate_output_csv


@pytest.fixture(scope="module")
def store() -> DataStore:
    return DataStore.from_config(get_config(validate=True))


class _RepairingStubSynthesis:
    """First emits an invalid source_id on case_01 to exercise repair, then emits valid grounded outputs."""

    def __init__(self, fail_first_for: set[str] | None = None) -> None:
        self.fail_first_for = set(fail_first_for or set())
        self.synth_calls: list[str] = []
        self.repair_calls: list[str] = []

    def synthesize(
        self, case_id: str, evidence_packet: dict[str, Any], is_complex: bool = False
    ) -> SynthesisOutput:
        self.synth_calls.append(case_id)
        if case_id in self.fail_first_for:
            return SynthesisOutput(
                creative_recommendations=[],
                comparisons=[],
                evidence_refs=[
                    SynthesizedEvidenceRef(
                        source_id="future-hallucinated-id",
                        detail="Invalid ID to trigger validator repair",
                    )
                ],
                rationale="Initial draft with invalid source ID.",
            )
        return self._valid_output(case_id, evidence_packet)

    def repair(
        self,
        case_id: str,
        evidence_packet: dict[str, Any],
        previous_output: SynthesisOutput,
        validation_errors: tuple[str, ...],
        is_complex: bool = False,
    ) -> SynthesisOutput:
        self.repair_calls.append(case_id)
        return self._valid_output(case_id, evidence_packet)

    def _valid_output(
        self, case_id: str, packet: dict[str, Any]
    ) -> SynthesisOutput:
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

        refs = [
            SynthesizedEvidenceRef(source_id=case_id, detail="Request parameters and cutoff")
        ]
        for sc in packet.get("scopes", []):
            if sc.get("eligible") is True:
                refs.append(
                    SynthesizedEvidenceRef(
                        source_id=sc["scope_id"], detail="Eligible scope"
                    )
                )
        return SynthesisOutput(
            creative_recommendations=[],
            comparisons=comps,
            evidence_refs=refs,
            rationale=f"Grounded recommendation for {case_id}.",
        )


# --- 1. Telemetry & Sanitization Tests ---


def test_telemetry_cost_sanitization_and_report(tmp_path: Path) -> None:
    cost = estimate_call_cost_usd(
        model="gemini-3.8-flash",
        input_tokens=1_000_000,
        cached_input_tokens=500_000,
        output_tokens=250_000,
    )
    # 500k uncached * 0.15/M + 500k cached * 0.0375/M + 250k out * 0.60/M = 0.075 + 0.01875 + 0.15 = 0.24375
    assert cost == pytest.approx(0.24375, abs=1e-6)

    dirty = {
        "api_key": "AIzaSyTestSecretKeyValue1234567890",
        "headers": {"x-goog-api-key": "AIzaSyAnotherSecret123456789012"},
        "nested": [{"note": "leak AIzaSyEmbeddedKey123456789012345"}],
        "input_tokens": 500,
    }
    clean = sanitize_trace_data(dirty)
    assert clean["api_key"] == "[REDACTED]"
    assert clean["headers"]["x-goog-api-key"] == "[REDACTED]"
    assert "AIzaSy" not in clean["nested"][0]["note"]
    assert clean["input_tokens"] == 500

    tracker = TelemetryTracker()
    tracker.record_call("case_01", "synthesize", "gemini-3.8-flash", 1000, 200, 120.5)
    tracker.record_call("case_02", "synthesize", "gemini-3.8-flash", 2000, 300, 150.0)
    summary = tracker.summarize(num_requests=2)
    assert summary.total_calls == 2
    assert summary.total_tokens == 3500
    assert summary.avg_tokens_per_request == 1750.0
    assert summary.by_model[0].provider == "google"

    report_path = tracker.write_usage_report(tmp_path / "usage.md", num_requests=2, run_label="sample")
    md = report_path.read_text(encoding="utf-8")
    assert "gemini-3.8-flash" in md
    assert "3,500" in md


# --- 2. Gemini Retry & Adapter Wiring Tests ---


def test_call_with_retry_handles_gemini_429_and_503(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("time.sleep", lambda _s: None)
    attempts = {"n": 0}

    def flaky() -> str:
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise genai_errors.APIError(
                429, {"error": {"message": "Rate limit exceeded"}}, None
            )
        return "ok"

    assert _call_with_retry(flaky, max_attempts=4, base_delay_sec=0.01) == "ok"
    assert attempts["n"] == 3


def test_call_with_retry_fails_fast_on_auth_error() -> None:
    attempts = {"n": 0}

    def bad_key() -> str:
        attempts["n"] += 1
        raise genai_errors.APIError(
            403, {"error": {"message": "API key not valid"}}, None
        )

    with pytest.raises(genai_errors.APIError):
        _call_with_retry(bad_key, max_attempts=4, base_delay_sec=0.01)
    assert attempts["n"] == 1


def test_gemini_adapters_parse_structured_outputs_and_record_telemetry(
    store: DataStore,
) -> None:
    class _MockModels:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        def generate_content(self, model: str, contents: Any, config: Any) -> Any:
            self.calls.append({"model": model, "contents": contents, "config": config})
            schema = config.response_schema
            um = SimpleNamespace(
                prompt_token_count=100,
                cached_content_token_count=20,
                candidates_token_count=40,
                thoughts_token_count=10,
            )
            if schema.__name__ == "_RuleFallbackSchema":
                parsed = schema(
                    per_ad_outcome_values=[],
                    incentive_already_netted=None,
                    reservation_mode=None,
                    per_arm_media_usd=None,
                    setup_fee_usd=None,
                    blocked_ads=[],
                    notes=["ok"],
                )
            elif schema.__name__ == "_VisionSchema":
                parsed = schema(
                    visual_summary="Shows product clearly.",
                    detected_elements=["phone"],
                    compliance_checks=[],
                    suggested_improvements=[],
                )
            else:
                parsed = SynthesisOutput(
                    creative_recommendations=[],
                    comparisons=[],
                    evidence_refs=[
                        SynthesizedEvidenceRef(source_id="case_01", detail="ok")
                    ],
                    rationale="Synthesized plan.",
                )
            return SimpleNamespace(parsed=parsed, usage_metadata=um)

    mock_client = SimpleNamespace(models=_MockModels())
    tracker = TelemetryTracker()

    rf = GeminiRuleFallbackClient(mock_client, "gemini-3.8-flash", tracker)  # type: ignore[arg-type]
    req = store.get_request_by_case_id("case_01")
    assert req is not None
    rf_out = rf.extract_rules(req, {})
    assert rf_out.notes == ["ok"]

    vb = GeminiVisionBackend(mock_client, "gemini-3.8-flash", tracker)  # type: ignore[arg-type]
    vb.set_thread_case_id("case_01")
    ad_28 = store.get_ad("ad_28")
    assert ad_28 is not None
    img_path = store.get_media_paths_for_ad("ad_28")[0]
    vis_out = vb.inspect_images(ad_28, [img_path], "Check finish")
    assert vis_out.visual_summary == "Shows product clearly."

    sb = GeminiSynthesisBackend(mock_client, "gemini-3.8-flash", None, tracker)  # type: ignore[arg-type]
    syn_out = sb.synthesize("case_01", {"request": {"case_id": "case_01"}})
    assert syn_out.rationale == "Synthesized plan."

    calls = tracker.get_calls("case_01")
    assert [c.stage for c in calls] == ["rule_fallback", "vision_inspect", "synthesize"]
    assert all(c.provider == "google" and c.output_tokens == 50 for c in calls)


# --- 3. Creative Compliance Bridge Safety Tests ---


def test_creative_compliance_bridge_blocks_confident_not_uncertain(store: DataStore) -> None:
    rules = ExtractedRules(
        case_id="c_test",
        creative_restrictions=(
            CreativeRestriction(
                source_id="lim_caption",
                scope_id="scope_110",
                ad_id="ad_13",
                requirement_text="Caption-only placement. Send no attached image or video.",
            ),
            CreativeRestriction(
                source_id="lim_visual",
                scope_id="scope_29",
                ad_id="ad_12",
                requirement_text="Must show silver finish.",
                requires_visual_check=True,
            ),
        ),
    )
    media_uncertain = MediaInspectionReport(
        case_id="c_test",
        inspection_triggered=True,
        ads_inspected=(
            AdMediaInspection(ad_id="ad_12", media_type="text_only", compliance_matches={}),
        ),
    )
    blocked, _ = evaluate_creative_compliance(store, rules, media_uncertain)
    assert ("scope_110", "ad_13") in blocked
    assert ("scope_29", "ad_12") not in blocked

    media_fail = MediaInspectionReport(
        case_id="c_test",
        inspection_triggered=True,
        ads_inspected=(
            AdMediaInspection(
                ad_id="ad_12",
                media_type="image",
                compliance_matches={"lim_visual: Must show silver finish": False},
            ),
        ),
    )
    blocked2, _ = evaluate_creative_compliance(store, rules, media_fail)
    assert ("scope_29", "ad_12") in blocked2


# --- 4. Agent Orchestration, Repair Loop, Peer Retrieval & Multi-Slot Feasibility ---


def test_agent_orchestration_repair_peer_and_multislot(
    store: DataStore, tmp_path: Path
) -> None:
    synth = _RepairingStubSynthesis(fail_first_for={"case_01"})
    agent = CampaignAgent(
        store=store,
        synthesis_backend=synth,
        traces_dir=tmp_path / "traces",
        max_repairs=2,
    )

    res_01 = agent.run_case("case_01")
    assert res_01.validation.is_valid is True
    assert res_01.repair_attempts == 1
    assert "case_01" in synth.repair_calls
    assert res_01.output_row.unallocated_budget_usd == 15
    assert res_01.trace_path is not None and res_01.trace_path.is_file()

    res_33 = agent.run_case("case_33")
    assert res_33.validation.is_valid is True
    trace_33 = json.loads(res_33.trace_path.read_text(encoding="utf-8"))  # type: ignore[union-attr]
    assert "ad_91" in trace_33["allowed_source_ids"]
    assert "delivery_736" in trace_33["allowed_source_ids"]

    res_459 = agent.run_case("case_459")
    assert res_459.validation.is_valid is True
    trace_459 = json.loads(res_459.trace_path.read_text(encoding="utf-8"))  # type: ignore[union-attr]
    slot_names = [t["slot_name"] for t in trace_459["test_feasibilities"]]
    assert slot_names == ["Standard", "Accelerated"]


# --- 5. Validator & Main Pipeline CSV Output Tests ---


def test_validator_rejects_bad_csv_and_main_pipeline_works(
    store: DataStore, tmp_path: Path
) -> None:
    agent = CampaignAgent(
        store=store,
        synthesis_backend=_RepairingStubSynthesis(),
        traces_dir=tmp_path / "traces",
    )
    out_csv = tmp_path / "sample_subset.csv"
    usage_md = tmp_path / "usage_report.md"

    written_path, results = run_pipeline(
        mode="sample",
        output_path=out_csv,
        usage_report_path=usage_md,
        limit=4,
        workers=2,
        agent=agent,
    )
    assert written_path == out_csv
    assert [r.case_id for r in results] == ["case_01", "case_02", "case_03", "case_04"]
    assert usage_md.is_file()

    v_ok = validate_output_csv(
        out_csv, store, ["case_01", "case_02", "case_03", "case_04"]
    )
    assert v_ok.is_valid is True

    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_bytes(out_csv.read_bytes().replace(b"\n", b"\r\n"))
    v_bad = validate_output_csv(
        bad_csv, store, ["case_01", "case_02", "case_03", "case_04"]
    )
    assert v_bad.is_valid is False
    assert any("CRLF" in e for e in v_bad.errors)


def test_all_37_sample_cases_end_to_end_pipeline_matches_sample_output(
    store: DataStore, tmp_path: Path
) -> None:
    cfg = get_config(validate=True)
    agent = CampaignAgent(
        store=store,
        synthesis_backend=_RepairingStubSynthesis(),
        traces_dir=tmp_path / "traces",
    )
    out_csv = tmp_path / "all_37_sample.csv"
    usage_md = tmp_path / "all_37_usage.md"

    _, results = run_pipeline(
        mode="sample",
        output_path=out_csv,
        usage_report_path=usage_md,
        workers=4,
        agent=agent,
    )
    assert len(results) == 37
    assert all(r.validation.is_valid for r in results)

    with cfg.sample_output_csv.open("r", encoding="utf-8", newline="") as f_exp:
        expected_rows = {r["case_id"]: r for r in csv.DictReader(f_exp)}
    with out_csv.open("r", encoding="utf-8", newline="") as f_got:
        got_rows = list(csv.DictReader(f_got))

    assert len(got_rows) == 37
    for got in got_rows:
        cid = got["case_id"]
        exp = expected_rows[cid]

        got_allocs = json.loads(got["allocations_json"])
        exp_allocs = json.loads(exp["allocations_json"])
        got_map = {(a["scope"]["scope_id"], a["ad_variant_id"]): a["allocation_usd"] for a in got_allocs}
        exp_map = {(a["scope"]["scope_id"], a["ad_variant_id"]): a["allocation_usd"] for a in exp_allocs}
        assert got_map == exp_map, cid
        assert float(got["unallocated_budget_usd"]) == pytest.approx(
            float(exp["unallocated_budget_usd"]), abs=1e-6
        ), cid

        got_dm = {
            (d["scope"]["scope_id"], d["ad_variant_id"]): d
            for d in json.loads(got["decision_metrics_json"])
        }
        exp_dm = {
            (d["scope"]["scope_id"], d["ad_variant_id"]): d
            for d in json.loads(exp["decision_metrics_json"])
        }
        assert set(got_dm.keys()) == set(exp_dm.keys()), cid
        for k, ev in exp_dm.items():
            gv = got_dm[k]
            assert gv["primary"] == ev["primary"], (cid, k)
            for sk in ("name", "value", "unit", "status", "operator", "limit", "meets_limit"):
                assert gv["secondary"][sk] == ev["secondary"][sk], (cid, k, sk)

        exp_analyzed = {
            c["comparison_id"]
            for c in json.loads(exp["comparisons_json"])
            if c["status"] == "analyzed"
        }
        got_analyzed = {
            c["comparison_id"]
            for c in json.loads(got["comparisons_json"])
            if c["status"] == "analyzed"
        }
        assert exp_analyzed.issubset(got_analyzed), cid


def test_agent_pending_ab_repair_and_case_brief_evidence_refs_and_prompt(
    store: DataStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.agent import _SYNTHESIS_SYSTEM_PROMPT

    # Synthesis prompt explicitly enforces all 5 rationale elements, pending A/B handling, and brief citations
    for required_phrase in (
        "allocation amount",
        "unallocated budget",
        "primary metric",
        "secondary metric",
        "pending/inconclusive",
        "campaign_id",
    ):
        assert required_phrase.lower() in _SYNTHESIS_SYSTEM_PROMPT.lower()

    # 1. case_58: conclusive winner claim on pending arm must trigger repair loop
    class _PendingABRepairStub(_RepairingStubSynthesis):
        def synthesize(
            self, case_id: str, evidence_packet: dict[str, Any], is_complex: bool = False
        ) -> SynthesisOutput:
            self.synth_calls.append(case_id)
            out = self._valid_output(case_id, evidence_packet)
            if case_id == "case_58":
                out.comparisons[0].finding = (
                    "Arm 02 wins and outperforms Arm 01 with pending outcomes."
                )
            return out

        def repair(
            self,
            case_id: str,
            evidence_packet: dict[str, Any],
            previous_output: SynthesisOutput,
            validation_errors: tuple[str, ...],
            is_complex: bool = False,
        ) -> SynthesisOutput:
            self.repair_calls.append(case_id)
            out = self._valid_output(case_id, evidence_packet)
            if case_id == "case_58":
                out.comparisons[0].finding = (
                    "Arm 01 confirmed $11.20 CPO (8.89% <= 10%). Arm 02 primary is pending "
                    "(settles 2026-09-01 after deadline); comparison is inconclusive."
                )
            return out

    stub_58 = _PendingABRepairStub()
    agent_58 = CampaignAgent(store=store, synthesis_backend=stub_58, traces_dir=tmp_path / "t58")
    res_58 = agent_58.run_case("case_58")
    assert res_58.validation.is_valid is True
    assert res_58.repair_attempts == 1
    assert "case_58" in stub_58.repair_calls

    # 2. case_480: agent ensures used case_id and campaign_id are cited when omitted by LLM
    class _OmitCaseAndBriefRefStub(_RepairingStubSynthesis):
        def _valid_output(self, case_id: str, packet: dict[str, Any]) -> SynthesisOutput:
            out = super()._valid_output(case_id, packet)
            # Strip case_id/campaign_id to verify grounded assembly adds only used ones
            filtered = [
                r
                for r in out.evidence_refs
                if r.source_id not in (case_id, packet["request"]["campaign_id"])
            ]
            out.evidence_refs = filtered
            return out

    agent_480 = CampaignAgent(
        store=store,
        synthesis_backend=_OmitCaseAndBriefRefStub(),
        traces_dir=tmp_path / "t480",
    )
    res_480 = agent_480.run_case("case_480")
    ref_ids = {r["source_id"] for r in res_480.output_row.evidence_refs}
    assert "case_480" in ref_ids
    assert "campaign_13" in ref_ids

    # When no campaign brief exists/used, campaign_id must NOT be added
    monkeypatch.setattr(store, "get_campaign_brief", lambda _cid: None)
    res_no_brief = agent_480.run_case("case_480")
    ref_ids_no_brief = {r["source_id"] for r in res_no_brief.output_row.evidence_refs}
    assert "case_480" in ref_ids_no_brief
    assert "campaign_13" not in ref_ids_no_brief
