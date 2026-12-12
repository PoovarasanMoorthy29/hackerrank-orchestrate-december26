"""Phase 6: Deterministic schema, budget, eligibility, cap, and evidence-reference validator."""

from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .allocator import AllocationPlan
from .data_store import DataStore
from .metrics_engine import CaseMetricsBundle
from .models import StrictModel
from .temporal import TemporalCaseSnapshot

OUTPUT_CSV_HEADER: list[str] = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]

_PENDING_ACK_RE = re.compile(
    r"\b(pending|inconclusive|unsettled|unavailable|not\s+yet\s+settled|still\s+open|wait\s+for|cannot\s+conclude|settles?\s+on)\b",
    re.IGNORECASE,
)
_CONCLUSIVE_AB_CLAIM_RE = re.compile(
    r"\b(winner|wins|outperforms?|superior|proves?|conclusive|beats?|lift\s+of|clearly\s+better|should\s+switch)\b",
    re.IGNORECASE,
)
_RATIONALE_BUDGET_RE = re.compile(
    r"(\$|budget|unallocated|allocat|spend|booking|cap|remain)",
    re.IGNORECASE,
)
_RATIONALE_METRIC_RE = re.compile(
    r"(%|usd|\$|outcome|pending|zero|fail|cancel|return|refund|uninstall|rate|cpo|net)",
    re.IGNORECASE,
)


class CreativeRecommendationItem(BaseModel):
    """Schema for an object inside creative_recommendations_json."""

    model_config = ConfigDict(extra="allow", str_strip_whitespace=True)

    ad_variant_id: Optional[str] = None
    element: str = Field(min_length=1)
    proposed_change: str = Field(min_length=1)
    reference: Optional[str] = None
    reason: Optional[str] = None
    source_id: Optional[str] = None


class ComparisonItem(BaseModel):
    """Schema for an object inside comparisons_json."""

    model_config = ConfigDict(extra="allow", str_strip_whitespace=True)

    status: Literal["analyzed", "proposed"]
    comparison_id: Optional[str] = None
    arms: list[str] = Field(min_length=2)
    varied: list[str] = Field(min_length=1)
    held_fixed: list[str] = Field(min_length=1)
    finding: Optional[str] = None
    decision_rule: Optional[str] = None
    estimated_cost_usd: Optional[float] = None
    available_for_test_usd: Optional[float] = None
    fits_budget: Optional[bool] = None
    fits_deadline: Optional[bool] = None


class EvidenceRefItem(BaseModel):
    """Schema for an object inside evidence_refs_json."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    source_id: str = Field(min_length=1)
    detail: str = Field(min_length=1)


class OutputRowModel(StrictModel):
    """Validated representation of one row ready for output.csv serialization."""

    case_id: str = Field(min_length=1)
    allocations: list[dict[str, Any]]
    unallocated_budget_usd: int | float
    decision_metrics: list[dict[str, Any]]
    creative_recommendations: list[dict[str, Any]]
    comparisons: list[dict[str, Any]]
    evidence_refs: list[dict[str, Any]]
    rationale: str = Field(min_length=1)

    def to_csv_dict(self) -> dict[str, str]:
        """Serialize JSON columns into compact single-line JSON strings."""
        unalloc_str = (
            str(int(self.unallocated_budget_usd))
            if float(self.unallocated_budget_usd).is_integer()
            else str(round(float(self.unallocated_budget_usd), 2))
        )
        return {
            "case_id": self.case_id,
            "allocations_json": json.dumps(
                self.allocations, ensure_ascii=False, separators=(",", ":")
            ),
            "unallocated_budget_usd": unalloc_str,
            "decision_metrics_json": json.dumps(
                self.decision_metrics, ensure_ascii=False, separators=(",", ":")
            ),
            "creative_recommendations_json": json.dumps(
                self.creative_recommendations, ensure_ascii=False, separators=(",", ":")
            ),
            "comparisons_json": json.dumps(
                self.comparisons, ensure_ascii=False, separators=(",", ":")
            ),
            "evidence_refs_json": json.dumps(
                self.evidence_refs, ensure_ascii=False, separators=(",", ":")
            ),
            "rationale": " ".join(self.rationale.splitlines()).strip(),
        }


class ValidationResult(StrictModel):
    """Structured validation verdict with errors and non-fatal warnings."""

    is_valid: bool
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


def collect_allowed_source_ids(
    store: DataStore,
    case_id: str,
    snapshot: TemporalCaseSnapshot,
    extra_source_ids: Optional[set[str]] = None,
) -> set[str]:
    """Build the complete set of cutoff-valid source_id values citable for case_id."""
    allowed: set[str] = {case_id}
    req = store.get_request_by_case_id(case_id)
    if req is not None:
        allowed.add(req.campaign_id)

    for scope in store.get_scopes_by_case_id(case_id):
        allowed.add(scope.scope_id)

    for delivery in store.get_deliveries_by_case_id(case_id):
        allowed.add(delivery.delivery_id)
        allowed.add(delivery.ad_id)

    for out in snapshot.outcome_reports_by_key.values():
        if out.report is not None:
            allowed.add(out.report.report_id)

    for sec in snapshot.secondary_reports_by_key.values():
        if sec.report is not None:
            allowed.add(sec.report.report_id)

    for lim_bundle in snapshot.ad_limits_by_key.values():
        for lim in lim_bundle.visible_history:
            allowed.add(lim.limit_id)

    for ab in snapshot.ab_tests:
        allowed.add(ab.comparison_id)
        allowed.add(ab.arm_id)
        allowed.add(ab.delivery_id)
        d = store.get_delivery(ab.delivery_id)
        if d is not None:
            allowed.add(d.ad_id)
            allowed.add(d.scope_id)

    for segs in snapshot.video_segments_by_delivery_id.values():
        for seg in segs:
            allowed.add(seg.segment_report_id)

    if extra_source_ids:
        allowed.update(extra_source_ids)
    return allowed


def validate_case_output(
    row: OutputRowModel,
    store: DataStore,
    snapshot: TemporalCaseSnapshot,
    plan: AllocationPlan,
    metrics_bundle: CaseMetricsBundle,
    allowed_source_ids: Optional[set[str]] = None,
    require_test_feasibility: bool = False,
) -> ValidationResult:
    """Validate one case's OutputRowModel against locked numbers, schema, and evidence grounding."""
    errors: list[str] = []
    warnings: list[str] = []

    req = store.get_request_by_case_id(row.case_id)
    if req is None:
        return ValidationResult(is_valid=False, errors=(f"Unknown case_id: {row.case_id}",))

    # 1. Locked allocations & budget reconciliation
    expected_allocs = plan.to_allocations_json_dicts()
    if row.allocations != expected_allocs:
        errors.append("allocations_json does not match deterministic AllocationPlan")

    if not math.isclose(
        float(row.unallocated_budget_usd), plan.unallocated_budget_usd, abs_tol=1e-6
    ):
        errors.append(
            f"unallocated_budget_usd ({row.unallocated_budget_usd}) != plan ({plan.unallocated_budget_usd})"
        )

    alloc_sum = sum(float(a["allocation_usd"]) for a in row.allocations)
    if not math.isclose(
        alloc_sum + float(row.unallocated_budget_usd), req.budget_usd, abs_tol=1e-6
    ):
        errors.append(
            f"Budget mismatch: {alloc_sum} + {row.unallocated_budget_usd} != {req.budget_usd}"
        )

    # 2. Scope eligibility, secondary constraint, and cap verification
    scopes_by_id = {s.scope_id: s for s in store.get_scopes_by_case_id(row.case_id)}
    scope_totals: dict[str, float] = {}
    for alloc in row.allocations:
        sid = alloc["scope"]["scope_id"]
        aid = alloc["ad_variant_id"]
        amt = float(alloc["allocation_usd"])
        if amt <= 0:
            errors.append(f"Non-positive allocation {amt} for ({sid}, {aid})")

        sc = scopes_by_id.get(sid)
        if sc is None or sc.eligible is not True:
            errors.append(f"Funded scope {sid} is not eligible")

        m = metrics_bundle.get_scope_ad(sid, aid)
        if m is None:
            errors.append(f"Missing metrics for funded ({sid}, {aid})")
        else:
            if m.secondary.status != "confirmed" or m.secondary.meets_limit is not True:
                errors.append(f"Funded ({sid}, {aid}) fails secondary constraint or is unsettled")

        lim_bundle = snapshot.ad_limits_by_key.get((sid, aid))
        if lim_bundle and lim_bundle.active_limit is not None:
            if (
                lim_bundle.active_limit.max_spend_usd is not None
                and amt > lim_bundle.active_limit.max_spend_usd + 1e-6
            ):
                errors.append(
                    f"Allocation {amt} exceeds active ad_limit {lim_bundle.active_limit.max_spend_usd} for ({sid}, {aid})"
                )
            if lim_bundle.active_limit.remaining_capacity == 0:
                errors.append(f"Allocation for ({sid}, {aid}) violates remaining_capacity=0")

        scope_totals[sid] = scope_totals.get(sid, 0.0) + amt

    for sid, total in scope_totals.items():
        sc = scopes_by_id.get(sid)
        if sc and sc.max_spend_usd is not None and total > sc.max_spend_usd + 1e-6:
            errors.append(f"Scope {sid} total {total} exceeds max_spend_usd {sc.max_spend_usd}")

    # 3. decision_metrics_json structure and null/zero checks
    for dm in row.decision_metrics:
        for key in ("ad_variant_id", "scope", "primary", "secondary"):
            if key not in dm:
                errors.append(f"decision_metrics entry missing '{key}'")
        if "primary" in dm and "secondary" in dm:
            p = dm["primary"]
            s = dm["secondary"]
            if p.get("status") in ("pending", "unavailable") and p.get("value") is not None:
                errors.append("Pending/unavailable primary metric must use null value")
            if s.get("status") in ("pending", "unavailable"):
                if s.get("value") is not None or s.get("meets_limit") is not None:
                    errors.append("Pending/unavailable secondary metric must use null value and meets_limit")

    # 4. Creative recommendations validation
    valid_sources = allowed_source_ids or collect_allowed_source_ids(
        store, row.case_id, snapshot
    )
    for rec_dict in row.creative_recommendations:
        try:
            rec = CreativeRecommendationItem.model_validate(rec_dict)
        except ValidationError as exc:
            errors.append(f"Invalid creative_recommendation item: {exc}")
            continue
        if rec.source_id is not None and rec.source_id not in valid_sources:
            errors.append(
                f"Creative recommendation cites unknown/future source_id: {rec.source_id}"
            )

    # 5. Comparisons validation
    visible_comp_ids = {ab.comparison_id for ab in snapshot.ab_tests}
    ab_metrics_by_id = {ab.comparison_id: ab for ab in metrics_bundle.ab_comparisons}
    analyzed_ids: set[str] = set()
    proposed_items: list[ComparisonItem] = []
    for comp_dict in row.comparisons:
        try:
            comp = ComparisonItem.model_validate(comp_dict)
        except ValidationError as exc:
            errors.append(f"Invalid comparison item: {exc}")
            continue
        if comp.status == "analyzed":
            if not comp.comparison_id or comp.comparison_id not in visible_comp_ids:
                errors.append(
                    f"Analyzed comparison cites unknown/future comparison_id: {comp.comparison_id}"
                )
            else:
                analyzed_ids.add(comp.comparison_id)
            if not comp.finding:
                errors.append(f"Analyzed comparison {comp.comparison_id} missing 'finding'")
            elif comp.comparison_id in ab_metrics_by_id:
                ab_m = ab_metrics_by_id[comp.comparison_id]
                if any(a.primary.status in ("pending", "unavailable") for a in ab_m.arms):
                    if not _PENDING_ACK_RE.search(comp.finding) or _CONCLUSIVE_AB_CLAIM_RE.search(comp.finding):
                        errors.append(
                            f"Analyzed A/B {comp.comparison_id} must report pending/inconclusive status without claiming a conclusive winner"
                        )
        else:
            if comp.comparison_id is not None:
                errors.append("Proposed comparison must have comparison_id=null")
            if not comp.decision_rule:
                errors.append("Proposed comparison missing 'decision_rule'")
            proposed_items.append(comp)

    if visible_comp_ids and not visible_comp_ids.issubset(analyzed_ids):
        missing = sorted(visible_comp_ids - analyzed_ids)
        errors.append(f"Visible A/B comparison(s) omitted from comparisons_json: {missing}")

    if require_test_feasibility and plan.test_feasibility is not None:
        if not proposed_items:
            errors.append("Expected a proposed test with feasibility fields in comparisons_json")
        else:
            tf = plan.test_feasibility
            has_matching_feas = any(
                p.estimated_cost_usd is not None
                and math.isclose(p.estimated_cost_usd, tf.estimated_cost_usd, abs_tol=1e-6)
                and p.available_for_test_usd is not None
                and math.isclose(p.available_for_test_usd, tf.available_for_test_usd, abs_tol=1e-6)
                and p.fits_budget == tf.fits_budget
                for p in proposed_items
            )
            if not has_matching_feas:
                errors.append(
                    "Proposed comparison missing exact deterministic test feasibility fields"
                )

    # 6. Evidence references validation
    if not row.evidence_refs:
        errors.append("evidence_refs_json must not be empty")
    cited_ref_ids: set[str] = set()
    for ref_dict in row.evidence_refs:
        try:
            ref = EvidenceRefItem.model_validate(ref_dict)
        except ValidationError as exc:
            errors.append(f"Invalid evidence_ref item: {exc}")
            continue
        cited_ref_ids.add(ref.source_id)
        if ref.source_id not in valid_sources:
            errors.append(f"evidence_refs_json cites unknown/future source_id: {ref.source_id}")

    if req.case_id not in cited_ref_ids and req.campaign_id not in cited_ref_ids:
        warnings.append(
            f"evidence_refs_json omits both {req.case_id} and {req.campaign_id}"
        )

    if not row.rationale.strip():
        errors.append("rationale must not be empty")
    else:
        if not _RATIONALE_BUDGET_RE.search(row.rationale):
            warnings.append("rationale missing explicit allocation/unallocated budget mention")
        if not _RATIONALE_METRIC_RE.search(row.rationale):
            warnings.append("rationale missing explicit primary/secondary metric grounding")

    return ValidationResult(
        is_valid=(len(errors) == 0),
        errors=tuple(errors),
        warnings=tuple(warnings),
    )


def validate_output_csv(
    csv_path: Path,
    store: DataStore,
    expected_case_ids: list[str],
) -> ValidationResult:
    """Validate a generated output.csv file for encoding, LF endings, header, JSON, and budgets."""
    errors: list[str] = []
    if not csv_path.is_file():
        return ValidationResult(is_valid=False, errors=(f"CSV not found: {csv_path}",))

    raw_bytes = csv_path.read_bytes()
    if b"\r\n" in raw_bytes:
        errors.append("CSV contains CRLF line endings; LF required")
    try:
        raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        errors.append(f"CSV is not valid UTF-8: {exc}")

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != OUTPUT_CSV_HEADER:
            errors.append(
                f"Header mismatch: got {reader.fieldnames}, expected {OUTPUT_CSV_HEADER}"
            )
            return ValidationResult(is_valid=False, errors=tuple(errors))
        rows = list(reader)

    if len(rows) != len(expected_case_ids):
        errors.append(f"Row count {len(rows)} != expected {len(expected_case_ids)}")

    seen_ids: list[str] = []
    json_cols = [
        "allocations_json",
        "decision_metrics_json",
        "creative_recommendations_json",
        "comparisons_json",
        "evidence_refs_json",
    ]
    for idx, row in enumerate(rows, start=1):
        cid = row.get("case_id", "")
        seen_ids.append(cid)
        req = store.get_request_by_case_id(cid)
        if req is None:
            errors.append(f"Row {idx}: unknown case_id {cid!r}")
            continue

        parsed_cells: dict[str, list[dict[str, Any]]] = {}
        for col in json_cols:
            cell = row.get(col, "")
            if "\n" in cell or "\r" in cell:
                errors.append(f"{cid} {col}: JSON cell is not single-line")
            try:
                parsed = json.loads(cell)
            except json.JSONDecodeError as exc:
                errors.append(f"{cid} {col}: invalid JSON ({exc})")
                continue
            if not isinstance(parsed, list):
                errors.append(f"{cid} {col}: must be a JSON array")
                continue
            parsed_cells[col] = parsed

        try:
            unalloc = float(row["unallocated_budget_usd"])
        except (KeyError, ValueError):
            errors.append(f"{cid}: invalid unallocated_budget_usd")
            continue

        if "allocations_json" in parsed_cells:
            alloc_sum = sum(
                float(item.get("allocation_usd", 0))
                for item in parsed_cells["allocations_json"]
            )
            if not math.isclose(alloc_sum + unalloc, req.budget_usd, abs_tol=1e-6):
                errors.append(
                    f"{cid}: budget reconciliation failed ({alloc_sum} + {unalloc} != {req.budget_usd})"
                )

        if not (row.get("rationale") or "").strip():
            errors.append(f"{cid}: rationale is empty")

    if seen_ids != expected_case_ids:
        if set(seen_ids) != set(expected_case_ids):
            missing = sorted(set(expected_case_ids) - set(seen_ids))
            extra = sorted(set(seen_ids) - set(expected_case_ids))
            errors.append(f"case_id coverage mismatch (missing={missing[:5]}, extra={extra[:5]})")
        else:
            errors.append("case_id row ordering does not match input CSV order")

    return ValidationResult(is_valid=(len(errors) == 0), errors=tuple(errors))
