"""Phase 7 tests: Independent three-pillar evaluation framework."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from evaluation.evaluator import evaluate_case_row, evaluate_csv, render_evaluation_markdown
from evaluation.main import main as eval_main
from src.allocator import allocate_case
from src.config import get_config
from src.data_store import DataStore
from src.metrics_engine import compute_case_metrics
from src.rule_extractor import extract_case_rules
from src.temporal import build_temporal_case_snapshot


@pytest.fixture(scope="module")
def cfg():
    return get_config(validate=True)


@pytest.fixture(scope="module")
def store(cfg) -> DataStore:
    return DataStore.from_config(cfg)


@pytest.fixture(scope="module")
def sample_rows(cfg) -> dict[str, dict[str, str]]:
    with cfg.sample_output_csv.open("r", encoding="utf-8", newline="") as handle:
        return {r["case_id"]: r for r in csv.DictReader(handle)}


def _clone_row(row: dict[str, str]) -> dict[str, str]:
    return dict(row)


# --- 1. Reference Sample Output Verification ---


def test_evaluator_passes_all_37_known_sample_outputs(cfg, store: DataStore) -> None:
    report = evaluate_csv(
        csv_path=cfg.sample_output_csv,
        mode="sample",
        traces_dir=None,
        config=cfg,
        store=store,
    )
    assert report.evaluated_cases == 37
    assert report.expected_cases == 37
    assert report.csv_structural_errors == ()
    assert report.overall_counts.fail_count == 0
    assert report.pillar_1_counts.pass_count == 37
    assert report.pillar_1_counts.fail_count == 0
    assert report.pillar_3_counts.pass_count == 37
    assert report.pillar_3_counts.fail_count == 0

    md = render_evaluation_markdown(report)
    assert "Pillar 1 — Evidence Retrieval" in md
    assert "Pillar 2 — Reasoning & Comparison" in md
    assert "Pillar 3 — Client Constraints" in md
    assert "| case_01 |" in md
    assert "| case_637 |" in md


# --- 2. Pillar 1 Deliberate Invalid Output Tests ---


def test_pillar1_detects_future_evidence_leakage_and_bad_refs(
    cfg, store: DataStore, sample_rows: dict[str, dict[str, str]], tmp_path: Path
) -> None:
    # Future report ID cited in evidence_refs_json (case_13 has secondary-report_227 reported after as_of)
    row = _clone_row(sample_rows["case_13"])
    refs = json.loads(row["evidence_refs_json"])
    refs.append({"source_id": "secondary-report_227", "detail": "Leaked post-cutoff report"})
    row["evidence_refs_json"] = json.dumps(refs)

    verdict = evaluate_case_row(row, cfg, store)
    assert verdict.overall_status == "FAIL"
    assert verdict.pillar_1_evidence.status == "FAIL"
    checks = {c.name: c for c in verdict.pillar_1_evidence.checks}
    assert checks["future_evidence_leakage"].status == "FAIL"
    assert checks["evidence_references_valid"].status == "FAIL"

    # Trace containing future allowed_source_id must also trigger FAIL
    clean_row = _clone_row(sample_rows["case_13"])
    traces_dir = tmp_path / "traces"
    traces_dir.mkdir()
    (traces_dir / "case_13.json").write_text(
        json.dumps(
            {
                "case_id": "case_13",
                "campaign_id": store.get_request_by_case_id("case_13").campaign_id,
                "as_of": str(store.get_request_by_case_id("case_13").as_of),
                "allowed_source_ids": ["case_13", "secondary-report_227"],
            }
        ),
        encoding="utf-8",
    )
    trace_verdict = evaluate_case_row(clean_row, cfg, store, traces_dir=traces_dir)
    assert trace_verdict.pillar_1_evidence.status == "FAIL"

    # Missing eligible candidate in decision_metrics_json
    row_missing_dm = _clone_row(sample_rows["case_01"])
    dms = json.loads(row_missing_dm["decision_metrics_json"])
    row_missing_dm["decision_metrics_json"] = json.dumps(dms[:-1])
    dm_verdict = evaluate_case_row(row_missing_dm, cfg, store)
    assert dm_verdict.pillar_1_evidence.status == "FAIL"

    # Omitted peer evidence on peer benchmark request triggers WARN
    row_no_peer = _clone_row(sample_rows["case_33"])
    peer_refs = [
        r for r in json.loads(row_no_peer["evidence_refs_json"])
        if r["source_id"] not in ("ad_91", "delivery_736")
    ]
    row_no_peer["evidence_refs_json"] = json.dumps(peer_refs)
    peer_verdict = evaluate_case_row(row_no_peer, cfg, store)
    assert peer_verdict.pillar_1_evidence.status == "WARN"


# --- 3. Pillar 2 Deliberate Invalid Output Tests ---


def test_pillar2_detects_metric_null_ab_causal_timestamp_and_feasibility_errors(
    cfg, store: DataStore, sample_rows: dict[str, dict[str, str]]
) -> None:
    # 1. Wrong primary metric & turning confirmed 0 into null (case_24 has confirmed 0 outcomes)
    row_bad_metrics = _clone_row(sample_rows["case_24"])
    dms = json.loads(row_bad_metrics["decision_metrics_json"])
    for item in dms:
        if item["primary"]["value"] == 0:
            item["primary"]["value"] = None
            break
    else:
        dms[0]["primary"]["value"] = 999.99
    row_bad_metrics["decision_metrics_json"] = json.dumps(dms)
    v_metrics = evaluate_case_row(row_bad_metrics, cfg, store)
    assert v_metrics.pillar_2_reasoning.status == "FAIL"

    # 2. Missing visible A/B comparison (case_01 has ab-test_01)
    row_no_ab = _clone_row(sample_rows["case_01"])
    row_no_ab["comparisons_json"] = "[]"
    v_ab = evaluate_case_row(row_no_ab, cfg, store)
    assert v_ab.pillar_2_reasoning.status == "FAIL"
    assert any(c.name == "ab_comparisons_valid" and c.status == "FAIL" for c in v_ab.pillar_2_reasoning.checks)

    # 3. Invalid causal claim: attributing confounded multi-factor A/B lift to one factor alone (case_32)
    row_causal = _clone_row(sample_rows["case_32"])
    comps = json.loads(row_causal["comparisons_json"])
    comps[0]["finding"] = "This test proves cup count alone caused the 50% lift."
    row_causal["comparisons_json"] = json.dumps(comps)
    row_causal["rationale"] = "Use one cup because the experiment solely isolates cup count."
    v_causal = evaluate_case_row(row_causal, cfg, store)
    assert v_causal.pillar_2_reasoning.status == "FAIL"
    assert any(c.name == "causal_validity" and c.status == "FAIL" for c in v_causal.pillar_2_reasoning.checks)

    # 4. Fabricated video timestamp outside segment bounds (case_34)
    row_ts = _clone_row(sample_rows["case_34"])
    creatives = json.loads(row_ts["creative_recommendations_json"])
    creatives[0]["reference"] = "09:10-09:45 fabricated segment"
    row_ts["creative_recommendations_json"] = json.dumps(creatives)
    v_ts = evaluate_case_row(row_ts, cfg, store)
    assert v_ts.pillar_2_reasoning.status == "FAIL"

    # 5. Wrong test feasibility math (case_636)
    row_tf = _clone_row(sample_rows["case_636"])
    tf_comps = json.loads(row_tf["comparisons_json"])
    tf_comps[0]["estimated_cost_usd"] = 12345.0
    tf_comps[0]["fits_budget"] = False
    row_tf["comparisons_json"] = json.dumps(tf_comps)
    v_tf = evaluate_case_row(row_tf, cfg, store)
    assert v_tf.pillar_2_reasoning.status == "FAIL"
    assert any(c.name == "test_feasibility_validation" and c.status == "FAIL" for c in v_tf.pillar_2_reasoning.checks)


# --- 4. Pillar 3 Deliberate Invalid Output Tests ---


def test_pillar3_detects_budget_cap_eligibility_secondary_and_reservation_violations(
    cfg, store: DataStore, sample_rows: dict[str, dict[str, str]]
) -> None:
    # 1. Budget mismatch & cap violation (case_01)
    row_cap = _clone_row(sample_rows["case_01"])
    allocs = json.loads(row_cap["allocations_json"])
    allocs[0]["allocation_usd"] = 175
    row_cap["allocations_json"] = json.dumps(allocs)
    row_cap["unallocated_budget_usd"] = "0"
    v_cap = evaluate_case_row(row_cap, cfg, store)
    assert v_cap.pillar_3_constraints.status == "FAIL"
    p3_checks = {c.name: c for c in v_cap.pillar_3_constraints.checks}
    assert p3_checks["budget_reconciliation"].status == "FAIL"
    assert p3_checks["spending_caps_enforced"].status == "FAIL"

    # 2. Funding an ineligible scope (case_02 scope_35 has eligible=False)
    row_inelig = _clone_row(sample_rows["case_02"])
    row_inelig["allocations_json"] = json.dumps(
        [{"ad_variant_id": "ad_01", "scope": {"scope_id": "scope_35"}, "allocation_usd": 100}]
    )
    row_inelig["unallocated_budget_usd"] = str(
        store.get_request_by_case_id("case_02").budget_usd - 100
    )
    v_inelig = evaluate_case_row(row_inelig, cfg, store)
    assert v_inelig.pillar_3_constraints.status == "FAIL"
    assert any(
        c.name == "eligible_scopes_enforced" and c.status == "FAIL"
        for c in v_inelig.pillar_3_constraints.checks
    )

    # 3. Funding an ad that violates secondary metric limit (case_01 ad_13 in scope_110 has 12% > 10%)
    row_sec = _clone_row(sample_rows["case_01"])
    row_sec["allocations_json"] = json.dumps(
        [{"ad_variant_id": "ad_13", "scope": {"scope_id": "scope_110"}, "allocation_usd": 50}]
    )
    row_sec["unallocated_budget_usd"] = "130"
    v_sec = evaluate_case_row(row_sec, cfg, store)
    assert v_sec.pillar_3_constraints.status == "FAIL"
    assert any(
        c.name == "secondary_constraints_enforced" and c.status == "FAIL"
        for c in v_sec.pillar_3_constraints.checks
    )

    # 4. Partial or non-exclusive reservation block violation (scored case_54)
    snap54 = build_temporal_case_snapshot(store, "case_54")
    rules54 = extract_case_rules(store, "case_54", snapshot=snap54)
    mb54 = compute_case_metrics(
        store,
        "case_54",
        snapshot=snap54,
        per_ad_outcome_values=rules54.per_ad_outcome_values or None,
        incentive_cost_override_usd=0.0 if rules54.incentive_already_netted else None,
    )
    plan54 = allocate_case(store, "case_54", snapshot=snap54, metrics_bundle=mb54, options=rules54.to_allocation_options())
    req54 = store.get_request_by_case_id("case_54")
    dms54 = []
    for m in mb54.scope_ad_metrics:
        dms54.append(
            {
                "ad_variant_id": m.ad_id,
                "scope": {"scope_id": m.scope_id},
                "primary": m.primary.model_dump(),
                "secondary": m.secondary.model_dump(exclude={"numerator", "denominator"}),
            }
        )
    bad_res_row = {
        "case_id": "case_54",
        "allocations_json": json.dumps(
            [{"ad_variant_id": "ad_42", "scope": {"scope_id": "scope_336"}, "allocation_usd": 40}]
        ),
        "unallocated_budget_usd": str(req54.budget_usd - 40),
        "decision_metrics_json": json.dumps(dms54),
        "creative_recommendations_json": "[]",
        "comparisons_json": "[]",
        "evidence_refs_json": json.dumps([{"source_id": "case_54", "detail": "Request"}]),
        "rationale": f"Partial placement with ${req54.budget_usd - 40} unallocated.",
    }
    v_res = evaluate_case_row(bad_res_row, cfg, store)
    assert v_res.pillar_3_constraints.status == "FAIL"
    assert any(
        c.name == "allocation_ranking_and_reservations" and c.status == "FAIL"
        for c in v_res.pillar_3_constraints.checks
    )
    assert plan54 is not None


# --- 5. CLI Entry Point Tests ---


def test_evaluation_cli_writes_markdown_and_fails_on_error(
    cfg, sample_rows: dict[str, dict[str, str]], tmp_path: Path
) -> None:
    good_md = tmp_path / "good_eval.md"
    exit_good = eval_main(
        [
            "--mode",
            "sample",
            "--csv",
            str(cfg.sample_output_csv),
            "--no-traces",
            "--output",
            str(good_md),
            "--fail-on-error",
        ]
    )
    assert exit_good == 0
    text = good_md.read_text(encoding="utf-8")
    assert "## Summary Counts Across All Three Pillars" in text
    assert "| case_01 |" in text
    assert "| case_35 |" in text

    # Build a bad CSV (case_01 with empty rationale + wrong budget)
    bad_csv = tmp_path / "bad.csv"
    bad_row = _clone_row(sample_rows["case_01"])
    bad_row["unallocated_budget_usd"] = "999"
    bad_row["rationale"] = ""
    fieldnames = list(sample_rows["case_01"].keys())
    with bad_csv.open("w", encoding="utf-8", newline="\n") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerow(bad_row)

    bad_md = tmp_path / "bad_eval.md"
    exit_bad = eval_main(
        [
            "--mode",
            "sample",
            "--csv",
            str(bad_csv),
            "--case-id",
            "case_01",
            "--no-traces",
            "--output",
            str(bad_md),
            "--fail-on-error",
        ]
    )
    assert exit_bad == 1
    bad_text = bad_md.read_text(encoding="utf-8")
    assert "| case_01 | FAIL |" in bad_text


def test_projected_reservation_evaluation_and_candidate_evaluations_alias(
    cfg, store: DataStore, sample_rows: dict[str, dict[str, str]]
) -> None:
    # Verify AllocationPlan.candidates and backward-compatible candidate_evaluations alias
    for cid in ("case_54", "case_59"):
        snap = build_temporal_case_snapshot(store, cid)
        rules = extract_case_rules(store, cid, snapshot=snap)
        opts = rules.to_allocation_options()
        mb = compute_case_metrics(
            store,
            cid,
            snapshot=snap,
            per_ad_outcome_values=opts.per_ad_outcome_values or None,
            incentive_cost_override_usd=0.0 if opts.incentive_already_netted else None,
        )
        plan = allocate_case(store, cid, snapshot=snap, metrics_bundle=mb, options=opts)
        assert plan.candidate_evaluations == plan.candidates

        eligible_scopes = {s.scope_id for s in store.get_scopes_by_case_id(cid) if s.eligible is True}
        cand_by_key = {(c.scope_id, c.ad_id): c for c in plan.candidates}
        dms = []
        for m in mb.scope_ad_metrics:
            if m.scope_id not in eligible_scopes:
                continue
            cand = cand_by_key[(m.scope_id, m.ad_id)]
            primary = {
                "name": m.primary.name,
                "value": cand.primary_value,
                "unit": m.primary.unit,
                "status": "projected",
            }
            dms.append(
                {
                    "ad_variant_id": m.ad_id,
                    "scope": {"scope_id": m.scope_id},
                    "primary": primary,
                    "secondary": m.secondary.model_dump(exclude={"numerator", "denominator"}),
                }
            )

        valid_row = {
            "case_id": cid,
            "allocations_json": json.dumps(plan.to_allocations_json_dicts()),
            "unallocated_budget_usd": str(plan.unallocated_budget_output),
            "decision_metrics_json": json.dumps(dms),
            "creative_recommendations_json": "[]",
            "comparisons_json": "[]",
            "evidence_refs_json": json.dumps([{"source_id": cid, "detail": "Request parameters"}]),
            "rationale": f"Allocation for {cid} based on net value and ${plan.unallocated_budget_output} unallocated budget.",
        }
        verdict = evaluate_case_row(valid_row, cfg, store)
        assert verdict.pillar_2_reasoning.status == "PASS", verdict.summary_reasons

        # Wrong projected value must still FAIL primary_metric_recomputation
        bad_val_dms = json.loads(json.dumps(dms))
        bad_val_dms[0]["primary"]["value"] = 9999.0
        bad_val_row = dict(valid_row)
        bad_val_row["decision_metrics_json"] = json.dumps(bad_val_dms)
        bad_verdict = evaluate_case_row(bad_val_row, cfg, store)
        assert bad_verdict.pillar_2_reasoning.status == "FAIL"
        assert any(
            c.name == "primary_metric_recomputation" and c.status == "FAIL"
            for c in bad_verdict.pillar_2_reasoning.checks
        )

    # Non-reservation standard case claiming status='projected' must FAIL
    std_row = _clone_row(sample_rows["case_01"])
    std_dms = json.loads(std_row["decision_metrics_json"])
    std_dms[0]["primary"]["status"] = "projected"
    std_row["decision_metrics_json"] = json.dumps(std_dms)
    std_verdict = evaluate_case_row(std_row, cfg, store)
    assert std_verdict.pillar_2_reasoning.status == "FAIL"
    assert any(
        c.name == "primary_metric_recomputation" and c.status == "FAIL"
        for c in std_verdict.pillar_2_reasoning.checks
    )


def test_case58_pending_ab_causal_validity_pass_and_fail(cfg, store: DataStore) -> None:
    with cfg.output_csv.open("r", encoding="utf-8", newline="") as handle:
        scored_rows = {r["case_id"]: r for r in csv.DictReader(handle)}

    row_58 = dict(scored_rows["case_58"])
    verdict_ok = evaluate_case_row(row_58, cfg, store, traces_dir=cfg.traces_dir)
    assert verdict_ok.pillar_2_reasoning.status == "PASS", verdict_ok.summary_reasons

    # Claiming a conclusive winner on pending arm must FAIL causal_validity
    bad_win = dict(row_58)
    comps = json.loads(bad_win["comparisons_json"])
    comps[0]["finding"] = (
        "Arm 02 wins and outperforms Arm 01, proving the edit is superior with pending outcomes."
    )
    bad_win["comparisons_json"] = json.dumps(comps)
    v_win = evaluate_case_row(bad_win, cfg, store)
    assert v_win.pillar_2_reasoning.status == "FAIL"
    assert any(
        c.name == "causal_validity" and c.status == "FAIL"
        for c in v_win.pillar_2_reasoning.checks
    )

    # Omitting pending/inconclusive acknowledgment must FAIL causal_validity
    bad_omit = dict(row_58)
    comps2 = json.loads(bad_omit["comparisons_json"])
    comps2[0]["finding"] = "Arm 01 achieved 55 outcomes at $11.20 CPO and 8.89% failure rate."
    bad_omit["comparisons_json"] = json.dumps(comps2)
    v_omit = evaluate_case_row(bad_omit, cfg, store)
    assert v_omit.pillar_2_reasoning.status == "FAIL"
    assert any(
        c.name == "causal_validity" and c.status == "FAIL"
        for c in v_omit.pillar_2_reasoning.checks
    )


def test_case480_brief_evidence_warning_and_rationale_completeness_regression(
    cfg, store: DataStore
) -> None:
    with cfg.output_csv.open("r", encoding="utf-8", newline="") as handle:
        scored_rows = {r["case_id"]: r for r in csv.DictReader(handle)}

    # Unmodified row_480 lacks case_480 / campaign_13 -> evaluator flags WARN
    row_480 = dict(scored_rows["case_480"])
    v_480_warn = evaluate_case_row(row_480, cfg, store)
    assert v_480_warn.pillar_1_evidence.status == "WARN"

    # Adding the retrieved campaign_13 and case_480 refs resolves Pillar 1 WARN
    refs = json.loads(row_480["evidence_refs_json"])
    refs.extend(
        [
            {"source_id": "case_480", "detail": "Request budget and cutoff."},
            {"source_id": "campaign_13", "detail": "Fanout campaign brief."},
        ]
    )
    row_480_fixed = dict(row_480)
    row_480_fixed["evidence_refs_json"] = json.dumps(refs)
    v_480_pass = evaluate_case_row(row_480_fixed, cfg, store)
    assert v_480_pass.pillar_1_evidence.status == "PASS"

    # Incomplete rationale vs complete rationale on warning case_76 and case_219
    row_76_warn = dict(scored_rows["case_76"])
    assert evaluate_case_row(row_76_warn, cfg, store).pillar_2_reasoning.status == "WARN"

    row_76_fixed = dict(row_76_warn)
    row_76_fixed["rationale"] = (
        "Allocate $135 to ad_23 in scope_353 with $0 unallocated budget. "
        "Ad_23 achieves primary cost_per_outcome of $6.43 and meets the secondary "
        "approved_poster_share_of_qr_entries limit at 88.18% (>= 88.0%), while ad_21 "
        "fails at 83.33%."
    )
    assert evaluate_case_row(row_76_fixed, cfg, store).pillar_2_reasoning.status == "PASS"

    row_219_fixed = dict(scored_rows["case_219"])
    row_219_fixed["rationale"] = (
        "Allocate $130 to ad_13 in scope_137 with $0 unallocated budget, achieving "
        "confirmed primary cost_per_outcome of $9.00 and secondary 7-day uninstall rate "
        "of 4.0% (<= 10.0% limit). Limitation: ab-test_219 is confounded by audience expansion "
        "into scope_139."
    )
    assert evaluate_case_row(row_219_fixed, cfg, store).pillar_2_reasoning.status == "PASS"
