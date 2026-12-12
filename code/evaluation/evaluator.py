"""Phase 7: Independent three-pillar evaluator (Evidence Retrieval, Reasoning & Comparison, Client Constraints)."""

from __future__ import annotations

import csv
import json
import math
import re
import sqlite3
from datetime import date
from pathlib import Path
from typing import Any, Literal, Optional

from src.allocator import (
    AllocationPlan,
    ReservationBlockSpec,
    allocate_case,
    evaluate_test_feasibility,
)
from src.config import ProjectConfig, get_config
from src.data_store import DataStore
from src.metrics_engine import CaseMetricsBundle, compute_case_metrics
from src.models import MarketingRequest, StrictModel
from src.rule_extractor import ExtractedRules, extract_case_rules
from src.temporal import TemporalCaseSnapshot, build_temporal_case_snapshot
from src.validator import (
    OUTPUT_CSV_HEADER,
    ComparisonItem,
    CreativeRecommendationItem,
    EvidenceRefItem,
    collect_allowed_source_ids,
)

VerdictStatus = Literal["PASS", "WARN", "FAIL"]

_TIMESTAMP_RANGE_RE = re.compile(
    r"(\d{1,2}):(\d{2})(?:\.\d+)?\s*[–-]\s*(\d{1,2}):(\d{2})(?:\.\d+)?"
)
_BOTH_VARIED_RE = re.compile(
    r"\bboth\s+([a-z0-9 _-]+?)\s+and\s+([a-z0-9 _-]+?)(?:\.|,|;|$)", re.IGNORECASE
)
_ISOLATION_CLAIM_RE = re.compile(
    r"\b(isolates?|proves?|solely\s+due\s+to|caused\s+by)\b", re.IGNORECASE
)
_CONFOUND_ACK_RE = re.compile(
    r"\b(both|confound|varied|multiple|together|as\s+tested|own\s+test|follow-?up|separat)\b",
    re.IGNORECASE,
)
_PEER_KEYWORDS_RE = re.compile(
    r"\b(peer|competitor|comparable|benchmark)\b", re.IGNORECASE
)
_TEST_ASK_RE = re.compile(
    r"\b(a/b\s+test|follow-?up\s+test|propose\s+a\s+test|what\s+to\s+test|test\s+design|next\s+test)\b",
    re.IGNORECASE,
)
_PENDING_ACK_RE = re.compile(
    r"\b(pending|inconclusive|unsettled|unavailable|not\s+yet\s+settled|still\s+open|wait\s+for|cannot\s+conclude|settles?\s+on)\b",
    re.IGNORECASE,
)
_CONCLUSIVE_AB_CLAIM_RE = re.compile(
    r"\b(winner|wins|outperforms?|superior|proves?|conclusive|beats?|lift\s+of|clearly\s+better|should\s+switch)\b",
    re.IGNORECASE,
)


class CheckFinding(StrictModel):
    """Single atomic check inside one evaluation pillar."""

    name: str
    status: VerdictStatus
    detail: str


class PillarVerdict(StrictModel):
    """Verdict and granular findings for one of the three evaluation pillars."""

    status: VerdictStatus
    checks: tuple[CheckFinding, ...] = ()
    reasons: tuple[str, ...] = ()


class CaseEvaluation(StrictModel):
    """Complete independent three-pillar verdict for one marketing request case."""

    case_id: str
    overall_status: VerdictStatus
    pillar_1_evidence: PillarVerdict
    pillar_2_reasoning: PillarVerdict
    pillar_3_constraints: PillarVerdict
    summary_reasons: tuple[str, ...] = ()


class PillarCounts(StrictModel):
    """Pass/Warn/Fail distribution across evaluated cases."""

    pass_count: int = 0
    warn_count: int = 0
    fail_count: int = 0


class EvaluationReport(StrictModel):
    """Aggregated evaluation report across a CSV dataset run."""

    mode: str
    csv_path: str
    evaluated_cases: int
    expected_cases: int
    csv_structural_errors: tuple[str, ...] = ()
    overall_counts: PillarCounts
    pillar_1_counts: PillarCounts
    pillar_2_counts: PillarCounts
    pillar_3_counts: PillarCounts
    case_verdicts: tuple[CaseEvaluation, ...] = ()


def _worst_status(statuses: list[VerdictStatus]) -> VerdictStatus:
    if "FAIL" in statuses:
        return "FAIL"
    if "WARN" in statuses:
        return "WARN"
    return "PASS"


def _build_pillar_verdict(checks: list[CheckFinding]) -> PillarVerdict:
    status = _worst_status([c.status for c in checks])
    reasons = tuple(
        f"[{c.status}] {c.name}: {c.detail}"
        for c in checks
        if c.status != "PASS"
    )
    return PillarVerdict(status=status, checks=tuple(checks), reasons=reasons)


def _count_statuses(statuses: list[VerdictStatus]) -> PillarCounts:
    return PillarCounts(
        pass_count=sum(1 for s in statuses if s == "PASS"),
        warn_count=sum(1 for s in statuses if s == "WARN"),
        fail_count=sum(1 for s in statuses if s == "FAIL"),
    )


def _load_trace(traces_dir: Optional[Path], case_id: str) -> Optional[dict[str, Any]]:
    if traces_dir is None:
        return None
    path = traces_dir / f"{case_id}.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _independent_future_evidence(
    config: ProjectConfig,
    store: DataStore,
    request: MarketingRequest,
) -> tuple[set[str], dict[tuple[str, str], list[dict[str, Any]]]]:
    """Query raw SQLite tables directly for any post-as_of records linked to case_id."""
    as_of_str = request.as_of.isoformat()
    case_deliveries = store.get_deliveries_by_case_id(request.case_id)
    delivery_ids = {d.delivery_id for d in case_deliveries}
    scope_ids = {s.scope_id for s in store.get_scopes_by_case_id(request.case_id)}
    deliv_to_key = {d.delivery_id: (d.scope_id, d.ad_id) for d in case_deliveries}

    future_ids: set[str] = set()
    future_outcomes_by_key: dict[tuple[str, str], list[dict[str, Any]]] = {}

    if delivery_ids:
        placeholders = ",".join("?" for _ in delivery_ids)
        did_params = list(delivery_ids)

        with sqlite3.connect(f"file:{config.outcome_reports_db}?mode=ro", uri=True) as conn:
            rows = conn.execute(
                f"SELECT report_id, delivery_id, event, count, settles_on, reported_on "
                f"FROM outcome_reports WHERE delivery_id IN ({placeholders}) AND reported_on > ?",
                [*did_params, as_of_str],
            ).fetchall()
            for rid, did, event, cnt, settles_on, rep_on in rows:
                future_ids.add(str(rid))
                key = deliv_to_key.get(str(did))
                if key and str(event) == request.success_event:
                    future_outcomes_by_key.setdefault(key, []).append(
                        {"report_id": rid, "count": cnt, "settles_on": settles_on, "reported_on": rep_on}
                    )

        with sqlite3.connect(f"file:{config.secondary_reports_db}?mode=ro", uri=True) as conn:
            rows = conn.execute(
                f"SELECT report_id FROM secondary_reports "
                f"WHERE delivery_id IN ({placeholders}) AND reported_on > ?",
                [*did_params, as_of_str],
            ).fetchall()
            for (rid,) in rows:
                future_ids.add(str(rid))

        with sqlite3.connect(f"file:{config.ab_tests_db}?mode=ro", uri=True) as conn:
            rows = conn.execute(
                f"SELECT comparison_id FROM ab_tests "
                f"WHERE delivery_id IN ({placeholders}) AND reported_on > ?",
                [*did_params, as_of_str],
            ).fetchall()
            for (cid,) in rows:
                future_ids.add(str(cid))

        with sqlite3.connect(f"file:{config.video_segment_metrics_db}?mode=ro", uri=True) as conn:
            rows = conn.execute(
                f"SELECT segment_report_id FROM video_segment_metrics "
                f"WHERE delivery_id IN ({placeholders}) AND reported_on > ?",
                [*did_params, as_of_str],
            ).fetchall()
            for (sid,) in rows:
                future_ids.add(str(sid))

    if scope_ids:
        placeholders = ",".join("?" for _ in scope_ids)
        with sqlite3.connect(f"file:{config.ad_limits_db}?mode=ro", uri=True) as conn:
            rows = conn.execute(
                f"SELECT limit_id FROM ad_limits "
                f"WHERE scope_id IN ({placeholders}) AND reported_on > ?",
                [*list(scope_ids), as_of_str],
            ).fetchall()
            for (lid,) in rows:
                future_ids.add(str(lid))

    return future_ids, future_outcomes_by_key


def _collect_peer_source_ids(store: DataStore, request: MarketingRequest) -> tuple[set[str], set[str]]:
    """Return (cutoff_valid_peer_ids, future_peer_ids) for request.campaign_id."""
    valid: set[str] = set()
    future: set[str] = set()
    for ad in store.get_ads_by_campaign_id(request.campaign_id):
        if ad.ad_source != "peer":
            continue
        valid.add(ad.ad_id)
        for d in store.get_deliveries_by_ad_id(ad.ad_id):
            valid.add(d.delivery_id)
            valid.add(d.scope_id)
            for r in store.get_outcome_reports_by_delivery_id(d.delivery_id):
                if r.reported_on <= request.as_of:
                    valid.add(r.report_id)
                else:
                    future.add(r.report_id)
            for sr in store.get_secondary_reports_by_delivery_id(d.delivery_id):
                if sr.reported_on <= request.as_of:
                    valid.add(sr.report_id)
                else:
                    future.add(sr.report_id)
    return valid, future


def _parse_json_cell(raw_val: str) -> tuple[Optional[list[dict[str, Any]]], Optional[str]]:
    try:
        parsed = json.loads(raw_val)
    except (TypeError, json.JSONDecodeError) as exc:
        return None, f"Invalid JSON: {exc}"
    if not isinstance(parsed, list):
        return None, "Expected JSON array"
    for item in parsed:
        if not isinstance(item, dict):
            return None, "Expected array of JSON objects"
    return parsed, None


def _evaluate_pillar_1(
    config: ProjectConfig,
    store: DataStore,
    request: MarketingRequest,
    snapshot: TemporalCaseSnapshot,
    metrics_bundle: CaseMetricsBundle,
    parsed_cells: dict[str, list[dict[str, Any]]],
    trace_data: Optional[dict[str, Any]],
) -> PillarVerdict:
    """PILLAR 1 — Evidence Retrieval checks."""
    checks: list[CheckFinding] = []
    evidence_refs = parsed_cells["evidence_refs_json"]
    creative_recs = parsed_cells["creative_recommendations_json"]
    comparisons = parsed_cells["comparisons_json"]
    decision_metrics = parsed_cells["decision_metrics_json"]
    rationale = parsed_cells.get("_rationale", "")

    # 1. Campaign brief retrieval & alignment
    brief = store.get_campaign_brief(request.campaign_id)
    ref_ids = {str(r.get("source_id", "")).strip() for r in evidence_refs if isinstance(r, dict)}
    if brief is None:
        checks.append(
            CheckFinding(
                name="campaign_brief_retrieval",
                status="FAIL",
                detail=f"Missing campaign brief file for {request.campaign_id}",
            )
        )
    elif trace_data is not None and trace_data.get("campaign_id") != request.campaign_id:
        checks.append(
            CheckFinding(
                name="campaign_brief_retrieval",
                status="FAIL",
                detail=(
                    f"Trace campaign_id {trace_data.get('campaign_id')!r} != {request.campaign_id!r}"
                ),
            )
        )
    elif request.campaign_id not in ref_ids and request.case_id not in ref_ids:
        checks.append(
            CheckFinding(
                name="campaign_brief_retrieval",
                status="WARN",
                detail=f"Neither {request.campaign_id} nor {request.case_id} cited in evidence_refs_json",
            )
        )
    else:
        checks.append(
            CheckFinding(
                name="campaign_brief_retrieval",
                status="PASS",
                detail=f"Brief {request.campaign_id} verified ({brief.source_path.name})",
            )
        )

    # 2. Eligible scopes, ads & reports retrieved
    eligible_scope_ids = {
        s.scope_id
        for s in store.get_scopes_by_case_id(request.case_id)
        if s.eligible is True
    }
    expected_keys = {
        (m.scope_id, m.ad_id)
        for m in metrics_bundle.scope_ad_metrics
        if m.scope_id in eligible_scope_ids
    }
    output_keys: set[tuple[str, str]] = set()
    dm_bad_scope = False
    for dm in decision_metrics:
        aid = dm.get("ad_variant_id")
        sc = dm.get("scope") or {}
        sid = sc.get("scope_id") if isinstance(sc, dict) else None
        if aid and sid:
            output_keys.add((str(sid), str(aid)))
            scope_obj = store.get_scope(str(sid))
            if scope_obj is None or scope_obj.eligible is not True:
                dm_bad_scope = True

    missing_keys = sorted(expected_keys - output_keys)
    extra_keys = sorted(output_keys - expected_keys)
    if missing_keys or dm_bad_scope or extra_keys:
        checks.append(
            CheckFinding(
                name="scope_ad_report_retrieval",
                status="FAIL",
                detail=(
                    f"Eligible candidate mismatch: missing={missing_keys}, "
                    f"extra={extra_keys}, ineligible_in_metrics={dm_bad_scope}"
                ),
            )
        )
    else:
        checks.append(
            CheckFinding(
                name="scope_ad_report_retrieval",
                status="PASS",
                detail=f"Retrieved all {len(expected_keys)} eligible (scope, ad) candidate(s)",
            )
        )

    # 3. Future-reported evidence leakage (strictly reported_on > as_of)
    future_ids, future_outcomes_by_key = _independent_future_evidence(config, store, request)
    peer_valid, peer_future = _collect_peer_source_ids(store, request)
    all_future_ids = future_ids | peer_future

    cited_ids: set[str] = set(ref_ids)
    for rec in creative_recs:
        if isinstance(rec, dict) and rec.get("source_id"):
            cited_ids.add(str(rec["source_id"]).strip())
    for comp in comparisons:
        if isinstance(comp, dict) and comp.get("comparison_id"):
            cited_ids.add(str(comp["comparison_id"]).strip())

    leaked_cited = sorted(cited_ids & all_future_ids)
    leaked_trace: list[str] = []
    if trace_data is not None:
        trace_allowed = set(trace_data.get("allowed_source_ids") or [])
        leaked_trace = sorted(trace_allowed & all_future_ids)
        if str(trace_data.get("as_of", "")) != request.as_of.isoformat():
            leaked_trace.append(f"trace.as_of={trace_data.get('as_of')}")

    leaked_in_text = sorted(
        fid for fid in all_future_ids if re.search(rf"\b{re.escape(fid)}\b", rationale)
    )
    # Check if a pending/older outcome value silently took a post-as_of restated value
    leaked_numbers: list[str] = []
    for dm in decision_metrics:
        sid = (dm.get("scope") or {}).get("scope_id")
        aid = dm.get("ad_variant_id")
        key = (str(sid), str(aid))
        expected_m = metrics_bundle.get_scope_ad(str(sid), str(aid))
        if expected_m is None or key not in future_outcomes_by_key:
            continue
        p = dm.get("primary") or {}
        if expected_m.primary.status in ("pending", "unavailable") and p.get("status") == "confirmed":
            leaked_numbers.append(f"{key} used future confirmed status")

    if leaked_cited or leaked_trace or leaked_in_text or leaked_numbers:
        checks.append(
            CheckFinding(
                name="future_evidence_leakage",
                status="FAIL",
                detail=(
                    f"Future-reported leakage after {request.as_of}: cited={leaked_cited}, "
                    f"trace={leaked_trace}, text={leaked_in_text}, numeric={leaked_numbers}"
                ),
            )
        )
    else:
        checks.append(
            CheckFinding(
                name="future_evidence_leakage",
                status="PASS",
                detail=f"Zero future-reported leakage across {len(all_future_ids)} post-cutoff record(s)",
            )
        )

    # 4. Evidence references existence & schema
    allowed_sources = collect_allowed_source_ids(
        store, request.case_id, snapshot, extra_source_ids=peer_valid
    )
    if not evidence_refs:
        checks.append(
            CheckFinding(
                name="evidence_references_valid",
                status="FAIL",
                detail="evidence_refs_json must not be empty",
            )
        )
    else:
        ref_errors: list[str] = []
        for idx, item in enumerate(evidence_refs):
            try:
                parsed_ref = EvidenceRefItem.model_validate(item)
            except Exception as exc:  # pydantic ValidationError
                ref_errors.append(f"row[{idx}] invalid schema: {exc}")
                continue
            if parsed_ref.source_id not in allowed_sources:
                ref_errors.append(f"unknown/out-of-scope source_id={parsed_ref.source_id!r}")
        for idx, item in enumerate(creative_recs):
            if isinstance(item, dict) and item.get("source_id"):
                sid_val = str(item["source_id"]).strip()
                if sid_val not in allowed_sources:
                    ref_errors.append(
                        f"creative_recommendations[{idx}] unknown source_id={sid_val!r}"
                    )
        if ref_errors:
            checks.append(
                CheckFinding(
                    name="evidence_references_valid",
                    status="FAIL",
                    detail="; ".join(ref_errors),
                )
            )
        else:
            checks.append(
                CheckFinding(
                    name="evidence_references_valid",
                    status="PASS",
                    detail=f"All {len(evidence_refs)} evidence_refs verified against cutoff ground truth",
                )
            )

    # 5. Peer evidence check when relevant
    peer_requested = bool(_PEER_KEYWORDS_RE.search(request.question))
    cited_peer_ids = sorted(cited_ids & peer_valid)
    if peer_requested and peer_valid:
        if cited_peer_ids:
            checks.append(
                CheckFinding(
                    name="peer_evidence_retrieval",
                    status="PASS",
                    detail=f"Peer evidence cited: {cited_peer_ids}",
                )
            )
        else:
            checks.append(
                CheckFinding(
                    name="peer_evidence_retrieval",
                    status="WARN",
                    detail="Request mentions peer/competitor benchmark and peer ads exist, but no peer source_id cited",
                )
            )
    else:
        checks.append(
            CheckFinding(
                name="peer_evidence_retrieval",
                status="PASS",
                detail="Peer evidence not required or handled appropriately",
            )
        )

    return _build_pillar_verdict(checks)


def _evaluate_pillar_2(
    store: DataStore,
    request: MarketingRequest,
    snapshot: TemporalCaseSnapshot,
    rules: ExtractedRules,
    metrics_bundle: CaseMetricsBundle,
    plan: AllocationPlan,
    parsed_cells: dict[str, list[dict[str, Any]]],
    trace_data: Optional[dict[str, Any]],
) -> PillarVerdict:
    """PILLAR 2 — Reasoning & Comparison checks."""
    checks: list[CheckFinding] = []
    decision_metrics = parsed_cells["decision_metrics_json"]
    comparisons = parsed_cells["comparisons_json"]
    creative_recs = parsed_cells["creative_recommendations_json"]
    rationale = str(parsed_cells.get("_rationale", ""))
    unallocated_val = float(parsed_cells.get("_unallocated_budget_usd", 0.0))

    dm_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for dm in decision_metrics:
        aid = dm.get("ad_variant_id")
        sc = dm.get("scope") or {}
        sid = sc.get("scope_id") if isinstance(sc, dict) else None
        if aid and sid:
            dm_by_key[(str(sid), str(aid))] = dm

    # 1. Independent primary metric recomputation
    eligible_scope_ids = {
        s.scope_id
        for s in store.get_scopes_by_case_id(request.case_id)
        if s.eligible is True
    }
    prim_errors: list[str] = []
    sec_errors: list[str] = []
    for expected in metrics_bundle.scope_ad_metrics:
        if expected.scope_id not in eligible_scope_ids:
            continue
        key = (expected.scope_id, expected.ad_id)
        got = dm_by_key.get(key)
        if got is None:
            prim_errors.append(f"Missing {key} in decision_metrics_json")
            sec_errors.append(f"Missing {key} in decision_metrics_json")
            continue

        gp = got.get("primary") or {}
        ep = expected.primary
        if gp.get("name") != ep.name:
            prim_errors.append(f"{key} primary.name={gp.get('name')!r} != {ep.name!r}")
        if gp.get("unit") != ep.unit:
            prim_errors.append(f"{key} primary.unit={gp.get('unit')!r} != {ep.unit!r}")

        proj_cand = next(
            (
                c
                for c in plan.candidates
                if c.is_reservation_block
                and c.scope_id == expected.scope_id
                and c.ad_id == expected.ad_id
                and c.projected_outcomes is not None
                and c.primary_value is not None
            ),
            None,
        )
        is_valid_projected = (
            plan.mode == "reservation_exclusive"
            and proj_cand is not None
            and gp.get("status") == "projected"
        )

        if is_valid_projected:
            assert proj_cand is not None and proj_cand.primary_value is not None
            if gp.get("value") is None or not math.isclose(
                float(gp["value"]), float(proj_cand.primary_value), abs_tol=1e-2
            ):
                prim_errors.append(
                    f"{key} projected primary.value={gp.get('value')!r} != {proj_cand.primary_value!r}"
                )
        else:
            if gp.get("status") != ep.status:
                prim_errors.append(f"{key} primary.status={gp.get('status')!r} != {ep.status!r}")
            if ep.status in ("pending", "unavailable"):
                if gp.get("value") is not None:
                    prim_errors.append(f"{key} unsettled primary must be null, got {gp.get('value')!r}")
            else:
                if ep.value is None or gp.get("value") is None:
                    if ep.value != gp.get("value"):
                        prim_errors.append(f"{key} primary.value={gp.get('value')!r} != {ep.value!r}")
                elif not math.isclose(float(gp["value"]), float(ep.value), abs_tol=1e-2):
                    prim_errors.append(f"{key} primary.value={gp.get('value')!r} != {ep.value!r}")

        # 2. Independent secondary metric recomputation
        gs = got.get("secondary") or {}
        es = expected.secondary
        if gs.get("name") != es.name:
            sec_errors.append(f"{key} secondary.name={gs.get('name')!r} != {es.name!r}")
        if gs.get("operator") != es.operator:
            sec_errors.append(f"{key} secondary.operator={gs.get('operator')!r} != {es.operator!r}")
        if gs.get("limit") is None or not math.isclose(float(gs["limit"]), float(es.limit), abs_tol=1e-4):
            sec_errors.append(f"{key} secondary.limit={gs.get('limit')!r} != {es.limit!r}")
        if gs.get("status") != es.status:
            sec_errors.append(f"{key} secondary.status={gs.status!r} != {es.status!r}")
        if es.status in ("pending", "unavailable"):
            if gs.get("value") is not None or gs.get("meets_limit") is not None:
                sec_errors.append(
                    f"{key} unsettled secondary must have value=null and meets_limit=null"
                )
        else:
            if gs.get("value") is None or not math.isclose(float(gs["value"]), float(es.value or 0.0), abs_tol=1e-2):
                sec_errors.append(f"{key} secondary.value={gs.get('value')!r} != {es.value!r}")
            if gs.get("meets_limit") is not es.meets_limit:
                sec_errors.append(
                    f"{key} secondary.meets_limit={gs.get('meets_limit')!r} != {es.meets_limit!r}"
                )

    checks.append(
        CheckFinding(
            name="primary_metric_recomputation",
            status="FAIL" if prim_errors else "PASS",
            detail="; ".join(prim_errors) if prim_errors else "All primary metrics verified",
        )
    )
    checks.append(
        CheckFinding(
            name="secondary_metric_recomputation",
            status="FAIL" if sec_errors else "PASS",
            detail="; ".join(sec_errors) if sec_errors else "All secondary metrics and boundaries verified",
        )
    )

    # 3. A/B comparisons validation
    visible_ab_ids = {ab.comparison_id for ab in snapshot.ab_tests}
    ab_errors: list[str] = []
    analyzed_comps: list[ComparisonItem] = []
    proposed_comps: list[ComparisonItem] = []
    seen_analyzed_ids: set[str] = set()

    for idx, comp_dict in enumerate(comparisons):
        try:
            comp = ComparisonItem.model_validate(comp_dict)
        except Exception as exc:
            ab_errors.append(f"comparisons[{idx}] schema error: {exc}")
            continue
        if comp.status == "analyzed":
            analyzed_comps.append(comp)
            if not comp.comparison_id or comp.comparison_id not in visible_ab_ids:
                ab_errors.append(
                    f"Analyzed comparison {comp.comparison_id!r} not in visible ab_tests {sorted(visible_ab_ids)}"
                )
            else:
                seen_analyzed_ids.add(comp.comparison_id)
            if not comp.finding:
                ab_errors.append(f"Analyzed comparison {comp.comparison_id} missing 'finding'")
        else:
            proposed_comps.append(comp)
            if comp.comparison_id is not None:
                ab_errors.append("Proposed comparison must have comparison_id=null")
            if not comp.decision_rule:
                ab_errors.append("Proposed comparison missing 'decision_rule'")

    missing_ab = sorted(visible_ab_ids - seen_analyzed_ids)
    if missing_ab:
        ab_errors.append(f"Missing visible ab_test(s) from comparisons_json: {missing_ab}")

    if ab_errors:
        checks.append(
            CheckFinding(
                name="ab_comparisons_valid",
                status="FAIL",
                detail="; ".join(ab_errors),
            )
        )
    else:
        checks.append(
            CheckFinding(
                name="ab_comparisons_valid",
                status="PASS",
                detail=(
                    f"Verified {len(analyzed_comps)} analyzed and {len(proposed_comps)} proposed comparison(s)"
                ),
            )
        )

    # 4. Invalid causal conclusion detection
    causal_fails: list[str] = []
    causal_warns: list[str] = []

    # Check A/B arm settlement & multi-variable confound awareness
    ab_metrics_by_id = {ab.comparison_id: ab for ab in metrics_bundle.ab_comparisons}
    ab_rows_by_id: dict[str, list[Any]] = {}
    for ab in snapshot.ab_tests:
        ab_rows_by_id.setdefault(ab.comparison_id, []).append(ab)

    for comp in analyzed_comps:
        if not comp.comparison_id or comp.comparison_id not in ab_metrics_by_id:
            continue
        ab_m = ab_metrics_by_id[comp.comparison_id]
        if any(a.primary.status in ("pending", "unavailable") for a in ab_m.arms):
            finding_text = comp.finding or ""
            if not _PENDING_ACK_RE.search(finding_text) or _CONCLUSIVE_AB_CLAIM_RE.search(finding_text):
                causal_fails.append(
                    f"Analyzed A/B {comp.comparison_id} draws conclusion from unsettled/pending arm metrics"
                )
        ab_rows = ab_rows_by_id.get(comp.comparison_id, [])
        changed_texts = " ".join(r.changed_element for r in ab_rows)
        both_match = _BOTH_VARIED_RE.search(changed_texts)
        if both_match:
            # Multi-factor A/B test: varied list + finding/rationale must not attribute lift to one element alone
            varied_joined = " ".join(comp.varied).lower()
            factor1 = both_match.group(1).strip().lower().split()[-1]
            factor2 = both_match.group(2).strip().lower().split()[-1]
            if not (factor1 in varied_joined and factor2 in varied_joined):
                causal_warns.append(
                    f"A/B {comp.comparison_id} varied both {factor1} and {factor2}; varied={comp.varied}"
                )
            combined_text = f"{comp.finding or ''} {rationale}"
            if _ISOLATION_CLAIM_RE.search(combined_text) and not _CONFOUND_ACK_RE.search(combined_text):
                causal_fails.append(
                    f"A/B {comp.comparison_id} claims single-element causal isolation despite varying multiple factors"
                )

    # Check creative recommendations timestamps/claims against ground truth
    case_seg_ranges: list[tuple[float, float]] = []
    for segs in snapshot.video_segments_by_delivery_id.values():
        for seg in segs:
            case_seg_ranges.append((seg.segment_start_ms / 1000.0, seg.segment_end_ms / 1000.0))
    max_seg_end = max((end for _, end in case_seg_ranges), default=None)

    for idx, rec_dict in enumerate(creative_recs):
        try:
            rec = CreativeRecommendationItem.model_validate(rec_dict)
        except Exception as exc:
            causal_fails.append(f"creative_recommendations[{idx}] schema error: {exc}")
            continue
        if max_seg_end is not None and rec.reference:
            for m in _TIMESTAMP_RANGE_RE.finditer(rec.reference):
                s_sec = int(m.group(1)) * 60 + int(m.group(2))
                e_sec = int(m.group(3)) * 60 + int(m.group(4))
                if s_sec > e_sec or s_sec > max_seg_end + 10:
                    causal_fails.append(
                        f"creative_recommendations[{idx}] cites invalid timestamp {m.group(0)} beyond video segments (max {max_seg_end}s)"
                    )

    if causal_fails:
        checks.append(
            CheckFinding(
                name="causal_validity",
                status="FAIL",
                detail="; ".join(causal_fails),
            )
        )
    elif causal_warns:
        checks.append(
            CheckFinding(
                name="causal_validity",
                status="WARN",
                detail="; ".join(causal_warns),
            )
        )
    else:
        checks.append(
            CheckFinding(
                name="causal_validity",
                status="PASS",
                detail="No invalid causal or fabricated creative timestamp claims detected",
            )
        )

    # 5. Test feasibility validation
    if rules.test_specs:
        expected_feas = [
            evaluate_test_feasibility(ts.spec, available_for_test_usd=unallocated_val)
            for ts in rules.test_specs
        ]
        feas_errors: list[str] = []
        feas_warns: list[str] = []
        proposed_with_feas = [
            p for p in proposed_comps if p.estimated_cost_usd is not None and p.fits_budget is not None
        ]
        if not proposed_with_feas:
            feas_warns.append(
                "Request specifies test cost/timing parameters, but proposed comparison omits feasibility fields"
            )
        else:
            for p in proposed_with_feas:
                matched = False
                for ef in expected_feas:
                    cost_ok = math.isclose(float(p.estimated_cost_usd or 0.0), ef.estimated_cost_usd, abs_tol=1e-2)
                    avail_ok = (
                        p.available_for_test_usd is None
                        or math.isclose(float(p.available_for_test_usd), ef.available_for_test_usd, abs_tol=1e-2)
                    )
                    bud_ok = p.fits_budget == ef.fits_budget
                    dl_ok = (
                        p.fits_deadline is None
                        or ef.fits_deadline is None
                        or p.fits_deadline == ef.fits_deadline
                    )
                    if cost_ok and avail_ok and bud_ok and dl_ok:
                        matched = True
                        break
                if not matched:
                    feas_errors.append(
                        f"Proposed test feasibility {p.model_dump(include={'estimated_cost_usd','available_for_test_usd','fits_budget','fits_deadline'})} "
                        f"does not match independent calculation {[ef.model_dump() for ef in expected_feas]}"
                    )
        if feas_errors:
            checks.append(
                CheckFinding(name="test_feasibility_validation", status="FAIL", detail="; ".join(feas_errors))
            )
        elif feas_warns:
            checks.append(
                CheckFinding(name="test_feasibility_validation", status="WARN", detail="; ".join(feas_warns))
            )
        else:
            checks.append(
                CheckFinding(
                    name="test_feasibility_validation",
                    status="PASS",
                    detail="Test cost, available budget, and deadline feasibility verified",
                )
            )
    else:
        checks.append(
            CheckFinding(
                name="test_feasibility_validation",
                status="PASS",
                detail="No explicit test pricing/schedule feasibility required by request",
            )
        )

    # 6. Rationale completeness
    r_low = rationale.lower()
    if not rationale.strip():
        checks.append(
            CheckFinding(
                name="rationale_completeness",
                status="FAIL",
                detail="rationale is empty",
            )
        )
    else:
        gaps: list[str] = []
        has_budget_ref = (
            "$" in rationale
            or "budget" in r_low
            or "unallocated" in r_low
            or "allocate" in r_low
            or "spend" in r_low
            or "booking" in r_low
            or "cap" in r_low
            or "remain" in r_low
        )
        if not has_budget_ref:
            gaps.append("budget/allocation mention missing")
        has_metric_ref = (
            request.objective.replace("_", " ") in r_low
            or request.secondary_metric.replace("_", " ") in r_low
            or "%" in rationale
            or "$" in rationale
            or "outcome" in r_low
            or "pending" in r_low
            or "zero" in r_low
            or "fail" in r_low
            or "cancel" in r_low
            or "return" in r_low
            or "refund" in r_low
            or "uninstall" in r_low
            or "rate" in r_low
            or "cpo" in r_low
            or "net" in r_low
        )
        if not has_metric_ref:
            gaps.append("metric/constraint grounding missing")
        if _TEST_ASK_RE.search(request.question) and not proposed_comps and not analyzed_comps:
            gaps.append("request asks for a test comparison but comparisons_json is empty")

        if gaps:
            checks.append(
                CheckFinding(
                    name="rationale_completeness",
                    status="WARN",
                    detail="; ".join(gaps),
                )
            )
        else:
            checks.append(
                CheckFinding(
                    name="rationale_completeness",
                    status="PASS",
                    detail="Rationale covers objective, budget/unallocated spend, and constraints",
                )
            )

    return _build_pillar_verdict(checks)


def _evaluate_pillar_3(
    store: DataStore,
    request: MarketingRequest,
    snapshot: TemporalCaseSnapshot,
    rules: ExtractedRules,
    metrics_bundle: CaseMetricsBundle,
    plan: AllocationPlan,
    parsed_cells: dict[str, list[dict[str, Any]]],
    trace_data: Optional[dict[str, Any]],
) -> PillarVerdict:
    """PILLAR 3 — Client Constraints checks."""
    checks: list[CheckFinding] = []
    allocations = parsed_cells["allocations_json"]
    unallocated_val = float(parsed_cells.get("_unallocated_budget_usd", 0.0))

    # 1. Budget reconciliation
    budget_errors: list[str] = []
    alloc_sum = 0.0
    for idx, item in enumerate(allocations):
        try:
            amt = float(item["allocation_usd"])
        except (KeyError, TypeError, ValueError):
            budget_errors.append(f"allocations[{idx}] missing valid numeric allocation_usd")
            continue
        if amt <= 0:
            budget_errors.append(f"allocations[{idx}] must be > 0, got {amt}")
        alloc_sum += amt

    if unallocated_val < -1e-6:
        budget_errors.append(f"unallocated_budget_usd cannot be negative ({unallocated_val})")
    if not math.isclose(alloc_sum + unallocated_val, request.budget_usd, abs_tol=1e-4):
        budget_errors.append(
            f"allocations ({alloc_sum}) + unallocated ({unallocated_val}) != budget ({request.budget_usd})"
        )

    checks.append(
        CheckFinding(
            name="budget_reconciliation",
            status="FAIL" if budget_errors else "PASS",
            detail="; ".join(budget_errors) if budget_errors else f"Reconciles to ${request.budget_usd}",
        )
    )

    # 2. Scope & ad spending caps
    cap_errors: list[str] = []
    scope_totals: dict[str, float] = {}
    scopes_by_id = {s.scope_id: s for s in store.get_scopes_by_case_id(request.case_id)}
    for item in allocations:
        sc = item.get("scope") or {}
        sid = str(sc.get("scope_id", "")) if isinstance(sc, dict) else ""
        aid = str(item.get("ad_variant_id", ""))
        amt = float(item.get("allocation_usd", 0.0))
        scope_totals[sid] = scope_totals.get(sid, 0.0) + amt

        lim_bundle = snapshot.ad_limits_by_key.get((sid, aid))
        if lim_bundle and lim_bundle.active_limit is not None:
            al = lim_bundle.active_limit
            if al.max_spend_usd is not None and amt > al.max_spend_usd + 1e-4:
                cap_errors.append(
                    f"({sid}, {aid}) allocation ${amt} exceeds active ad_limit ${al.max_spend_usd}"
                )
            if al.remaining_capacity == 0:
                cap_errors.append(f"({sid}, {aid}) funded despite remaining_capacity=0")

    for sid, tot in scope_totals.items():
        scope_obj = scopes_by_id.get(sid)
        if scope_obj and scope_obj.max_spend_usd is not None and tot > scope_obj.max_spend_usd + 1e-4:
            cap_errors.append(
                f"Scope {sid} total ${tot} exceeds max_spend_usd ${scope_obj.max_spend_usd}"
            )

    checks.append(
        CheckFinding(
            name="spending_caps_enforced",
            status="FAIL" if cap_errors else "PASS",
            detail="; ".join(cap_errors) if cap_errors else "All scope and active ad caps respected",
        )
    )

    # 3. Eligible scopes enforcement & blocked creative rules
    elig_errors: list[str] = []
    blocked_pairs = set(rules.blocked_scope_ads)
    if trace_data and isinstance(trace_data.get("compliance_notes"), list):
        pass
    for item in allocations:
        sc = item.get("scope") or {}
        sid = str(sc.get("scope_id", "")) if isinstance(sc, dict) else ""
        aid = str(item.get("ad_variant_id", ""))
        scope_obj = scopes_by_id.get(sid)
        if scope_obj is None or scope_obj.eligible is not True:
            elig_errors.append(f"Funded scope {sid} is not eligible")
        if (sid, aid) in blocked_pairs:
            elig_errors.append(f"Funded ({sid}, {aid}) is blocked by creative/policy restriction")

    checks.append(
        CheckFinding(
            name="eligible_scopes_enforced",
            status="FAIL" if elig_errors else "PASS",
            detail="; ".join(elig_errors) if elig_errors else "Only eligible, non-blocked scopes funded",
        )
    )

    # 4. Secondary metric constraints enforcement
    sec_const_errors: list[str] = []
    for item in allocations:
        sc = item.get("scope") or {}
        sid = str(sc.get("scope_id", "")) if isinstance(sc, dict) else ""
        aid = str(item.get("ad_variant_id", ""))
        m = metrics_bundle.get_scope_ad(sid, aid)
        if m is None:
            sec_const_errors.append(f"No metrics record for funded ({sid}, {aid})")
        elif m.secondary.status != "confirmed" or m.secondary.meets_limit is not True:
            sec_const_errors.append(
                f"Funded ({sid}, {aid}) secondary status={m.secondary.status}, meets_limit={m.secondary.meets_limit}"
            )

    checks.append(
        CheckFinding(
            name="secondary_constraints_enforced",
            status="FAIL" if sec_const_errors else "PASS",
            detail="; ".join(sec_const_errors)
            if sec_const_errors
            else "All funded placements have confirmed passing secondary metrics",
        )
    )

    # 5. Allocation ranking and indivisible reservation block verification
    rank_errors: list[str] = []
    got_alloc_map = {
        (str((a.get("scope") or {}).get("scope_id", "")), str(a.get("ad_variant_id", ""))): round(
            float(a.get("allocation_usd", 0.0)), 2
        )
        for a in allocations
    }
    expected_alloc_map = {
        (a.scope.scope_id, a.ad_variant_id): round(float(a.allocation_usd), 2)
        for a in plan.allocations
    }

    # Verify indivisible reservation constraints explicitly
    if rules.reservation_mode or rules.reservation_blocks:
        res_specs = rules.reservation_blocks
        if rules.reservation_mode and len(allocations) > 1:
            rank_errors.append(
                f"Exclusive reservation rule violated: {len(allocations)} placements funded"
            )
        for key, amt in got_alloc_map.items():
            if key in res_specs and not math.isclose(amt, res_specs[key].price_usd, abs_tol=1e-2):
                rank_errors.append(
                    f"Indivisible block {key} funded at ${amt} != full block price ${res_specs[key].price_usd}"
                )

    if got_alloc_map != expected_alloc_map:
        # Allow visual-compliance override in trace when confident creative violation blocked an ad
        trace_compliant_block = False
        if trace_data is not None and trace_data.get("locked_allocations") is not None:
            trace_map = {
                (str((a.get("scope") or {}).get("scope_id", "")), str(a.get("ad_variant_id", ""))): round(
                    float(a.get("allocation_usd", 0.0)), 2
                )
                for a in trace_data["locked_allocations"]
            }
            if trace_map == got_alloc_map and trace_data.get("compliance_notes"):
                trace_compliant_block = True
        if not trace_compliant_block:
            rank_errors.append(
                f"Allocations {got_alloc_map} deviate from optimal deterministic plan {expected_alloc_map}"
            )

    checks.append(
        CheckFinding(
            name="allocation_ranking_and_reservations",
            status="FAIL" if rank_errors else "PASS",
            detail="; ".join(rank_errors)
            if rank_errors
            else "Allocation matches optimal objective ranking and reservation rules",
        )
    )

    return _build_pillar_verdict(checks)


def evaluate_case_row(
    row: dict[str, str],
    config: ProjectConfig,
    store: DataStore,
    traces_dir: Optional[Path] = None,
) -> CaseEvaluation:
    """Independently evaluate one output CSV row across all three pillars."""
    case_id = str(row.get("case_id", "")).strip()
    req = store.get_request_by_case_id(case_id)
    if req is None:
        fail = PillarVerdict(
            status="FAIL",
            checks=(
                CheckFinding(name="known_case_id", status="FAIL", detail=f"Unknown case_id {case_id!r}"),
            ),
            reasons=(f"[FAIL] known_case_id: Unknown case_id {case_id!r}",),
        )
        return CaseEvaluation(
            case_id=case_id or "<missing>",
            overall_status="FAIL",
            pillar_1_evidence=fail,
            pillar_2_reasoning=fail,
            pillar_3_constraints=fail,
            summary_reasons=fail.reasons,
        )

    json_cols = (
        "allocations_json",
        "decision_metrics_json",
        "creative_recommendations_json",
        "comparisons_json",
        "evidence_refs_json",
    )
    parsed_cells: dict[str, Any] = {}
    parse_errors: list[str] = []
    for col in json_cols:
        parsed, err = _parse_json_cell(row.get(col, ""))
        if err is not None or parsed is None:
            parse_errors.append(f"{col}: {err}")
            parsed_cells[col] = []
        else:
            parsed_cells[col] = parsed

    try:
        parsed_cells["_unallocated_budget_usd"] = float(row.get("unallocated_budget_usd", ""))
    except (TypeError, ValueError):
        parse_errors.append("unallocated_budget_usd: not a valid float")
        parsed_cells["_unallocated_budget_usd"] = 0.0

    parsed_cells["_rationale"] = str(row.get("rationale", ""))

    # Build independent ground-truth views using cutoff as_of (zero LLM calls)
    snap = build_temporal_case_snapshot(store, case_id)
    rules = extract_case_rules(store, case_id, snapshot=snap, llm_fallback=None)
    alloc_opts = rules.to_allocation_options()
    incentive_override = 0.0 if alloc_opts.incentive_already_netted else None
    metrics_bundle = compute_case_metrics(
        store,
        case_id,
        snapshot=snap,
        per_ad_outcome_values=alloc_opts.per_ad_outcome_values or None,
        incentive_cost_override_usd=incentive_override,
    )
    plan = allocate_case(
        store,
        case_id,
        snapshot=snap,
        metrics_bundle=metrics_bundle,
        options=alloc_opts,
    )
    trace_data = _load_trace(traces_dir, case_id)

    p1 = _evaluate_pillar_1(config, store, req, snap, metrics_bundle, parsed_cells, trace_data)
    p2 = _evaluate_pillar_2(store, req, snap, rules, metrics_bundle, plan, parsed_cells, trace_data)
    p3 = _evaluate_pillar_3(store, req, snap, rules, metrics_bundle, plan, parsed_cells, trace_data)

    if parse_errors:
        parse_finding = CheckFinding(
            name="json_and_numeric_parsing",
            status="FAIL",
            detail="; ".join(parse_errors),
        )
        p1 = _build_pillar_verdict([*p1.checks, parse_finding])

    overall = _worst_status([p1.status, p2.status, p3.status])
    summary = tuple([*p1.reasons, *p2.reasons, *p3.reasons])

    return CaseEvaluation(
        case_id=case_id,
        overall_status=overall,
        pillar_1_evidence=p1,
        pillar_2_reasoning=p2,
        pillar_3_constraints=p3,
        summary_reasons=summary,
    )


def evaluate_csv(
    csv_path: Path,
    mode: str = "sample",
    case_ids: Optional[list[str]] = None,
    limit: Optional[int] = None,
    traces_dir: Optional[Path] = None,
    config: Optional[ProjectConfig] = None,
    store: Optional[DataStore] = None,
) -> EvaluationReport:
    """Evaluate a CSV submission file against all three pillars and aggregate counts."""
    cfg = config or get_config(validate=True)
    data_store = store or DataStore.from_config(cfg)

    if mode == "sample":
        expected_reqs = data_store.get_sample_requests()
    elif mode == "scored":
        expected_reqs = data_store.get_scored_requests()
    else:
        raise ValueError(f"Unsupported mode: {mode!r}")

    if case_ids:
        wanted = set(case_ids)
        expected_reqs = [r for r in expected_reqs if r.case_id in wanted]
    if limit is not None:
        expected_reqs = expected_reqs[:limit]

    expected_ids = [r.case_id for r in expected_reqs]
    structural_errors: list[str] = []

    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    raw_bytes = csv_path.read_bytes()
    if b"\r\n" in raw_bytes:
        structural_errors.append("CSV contains CRLF line endings; LF required")

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != OUTPUT_CSV_HEADER:
            structural_errors.append(
                f"Header mismatch: got {reader.fieldnames}, expected {OUTPUT_CSV_HEADER}"
            )
        rows = list(reader)

    rows_by_id = {str(r.get("case_id", "")).strip(): r for r in rows}
    if not case_ids and limit is None:
        seen_ids = [str(r.get("case_id", "")).strip() for r in rows]
        if seen_ids != expected_ids:
            missing = sorted(set(expected_ids) - set(seen_ids))
            extra = sorted(set(seen_ids) - set(expected_ids))
            if missing or extra:
                structural_errors.append(
                    f"Case coverage mismatch (missing={len(missing)}, extra={len(extra)})"
                )
            else:
                structural_errors.append("CSV case_id row ordering does not match input CSV")

    verdicts: list[CaseEvaluation] = []
    for cid in expected_ids:
        row = rows_by_id.get(cid)
        if row is None:
            fail = PillarVerdict(
                status="FAIL",
                checks=(CheckFinding(name="row_present", status="FAIL", detail="Missing CSV row"),),
                reasons=("[FAIL] row_present: Missing CSV row",),
            )
            verdicts.append(
                CaseEvaluation(
                    case_id=cid,
                    overall_status="FAIL",
                    pillar_1_evidence=fail,
                    pillar_2_reasoning=fail,
                    pillar_3_constraints=fail,
                    summary_reasons=fail.reasons,
                )
            )
        else:
            verdicts.append(evaluate_case_row(row, cfg, data_store, traces_dir=traces_dir))

    return EvaluationReport(
        mode=mode,
        csv_path=str(csv_path),
        evaluated_cases=len(verdicts),
        expected_cases=len(expected_ids),
        csv_structural_errors=tuple(structural_errors),
        overall_counts=_count_statuses([v.overall_status for v in verdicts]),
        pillar_1_counts=_count_statuses([v.pillar_1_evidence.status for v in verdicts]),
        pillar_2_counts=_count_statuses([v.pillar_2_reasoning.status for v in verdicts]),
        pillar_3_counts=_count_statuses([v.pillar_3_constraints.status for v in verdicts]),
        case_verdicts=tuple(verdicts),
    )


def render_evaluation_markdown(report: EvaluationReport) -> str:
    """Render EvaluationReport into human-readable Markdown matching challenge specs."""
    lines = [
        f"# Independent Evaluation Report ({report.mode})",
        "",
        f"- **Evaluated CSV:** `{report.csv_path}`",
        f"- **Cases evaluated:** {report.evaluated_cases} / {report.expected_cases}",
        f"- **CSV structural checks:** {'PASS' if not report.csv_structural_errors else 'FAIL'}",
        "",
    ]
    if report.csv_structural_errors:
        lines.append("## Structural Errors")
        lines.append("")
        for err in report.csv_structural_errors:
            lines.append(f"- {err}")
        lines.append("")

    lines.extend(
        [
            "## Summary Counts Across All Three Pillars",
            "",
            "| Pillar | PASS | WARN | FAIL |",
            "| --- | ---: | ---: | ---: |",
            f"| **Overall Verdict** | {report.overall_counts.pass_count} | {report.overall_counts.warn_count} | {report.overall_counts.fail_count} |",
            f"| Pillar 1 — Evidence Retrieval | {report.pillar_1_counts.pass_count} | {report.pillar_1_counts.warn_count} | {report.pillar_1_counts.fail_count} |",
            f"| Pillar 2 — Reasoning & Comparison | {report.pillar_2_counts.pass_count} | {report.pillar_2_counts.warn_count} | {report.pillar_2_counts.fail_count} |",
            f"| Pillar 3 — Client Constraints | {report.pillar_3_counts.pass_count} | {report.pillar_3_counts.warn_count} | {report.pillar_3_counts.fail_count} |",
            "",
            "## Per-Case Verdicts",
            "",
            "| case_id | Overall | Pillar 1 (Evidence) | Pillar 2 (Reasoning) | Pillar 3 (Constraints) | Reasons / Findings |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )

    for v in report.case_verdicts:
        reasons_text = (
            "; ".join(v.summary_reasons).replace("|", "\\|").replace("\n", " ")
            if v.summary_reasons
            else "All checks passed"
        )
        lines.append(
            f"| {v.case_id} | {v.overall_status} | {v.pillar_1_evidence.status} | "
            f"{v.pillar_2_reasoning.status} | {v.pillar_3_constraints.status} | {reasons_text} |"
        )

    lines.append("")
    return "\n".join(lines)


def write_evaluation_markdown(report: EvaluationReport, output_path: Path) -> Path:
    """Write rendered Markdown report to output_path with UTF-8 and LF endings."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(render_evaluation_markdown(report), encoding="utf-8")
    return output_path
