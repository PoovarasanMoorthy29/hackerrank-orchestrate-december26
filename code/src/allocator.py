"""Phase 4: Deterministic budget allocation, reservation solver, and test feasibility engine."""

from __future__ import annotations

import math
import re
from datetime import date, timedelta
from typing import Literal, Mapping, Optional

from .data_store import DataStore
from .metrics_engine import CaseMetricsBundle, ScopeAdMetrics, compute_case_metrics
from .models import CaseScope, MarketingRequest, StrictModel
from .temporal import (
    ResolvedAdLimits,
    TemporalCaseSnapshot,
    build_temporal_case_snapshot,
)

_NET_PER_DOLLAR_RE = re.compile(
    r"net contribution per dollar of (?:observed )?ad spend", re.IGNORECASE
)
_FULL_BLOCK_EXCLUSIVE_RE = re.compile(
    r"(full-budget alternatives|use at most one|book at most one complete block|"
    r"no partial blocks?|no partial placement|indivisible booking)",
    re.IGNORECASE,
)
_POSITIVE_NET_REQUIRED_RE = re.compile(
    r"(if neither (?:offers|has) positive|pay for itself|positive contribution)",
    re.IGNORECASE,
)
_INCENTIVE_ALREADY_NETTED_RE = re.compile(
    r"already reflect returns and offer credits", re.IGNORECASE
)
_PER_AD_CONTRIB_RE = re.compile(
    r"\$([0-9]+(?:\.[0-9]+)?)\s+per\s+qualifying\s+(?:unit|order)\s+for\s+(ad_\d+)",
    re.IGNORECASE,
)
_EXTRA_AD_CONTRIB_RE = re.compile(r"and\s+\$([0-9]+(?:\.[0-9]+)?)\s+for\s+(ad_\d+)", re.IGNORECASE)
_LIMIT_CONTRIB_RE = re.compile(
    r"Contribution is \$([0-9]+(?:\.[0-9]+)?)\s+per qualifying (?:order|unit)",
    re.IGNORECASE,
)
_INDIVISIBLE_QUOTE_RE = re.compile(
    r"(?:Signed indivisible booking|Signed account finance terms for this full \$[0-9]+(?:\.[0-9]+)? booking)",
    re.IGNORECASE,
)


class ScopeRef(StrictModel):
    """Scope reference matching output_json.md allocations_json schema."""

    scope_id: str


class AllocationItem(StrictModel):
    """Single funded (ad_variant_id, scope_id, allocation_usd) placement."""

    ad_variant_id: str
    scope: ScopeRef
    allocation_usd: float

    def to_output_dict(self) -> dict[str, object]:
        amt: int | float = (
            int(self.allocation_usd)
            if float(self.allocation_usd).is_integer()
            else round(self.allocation_usd, 2)
        )
        return {
            "ad_variant_id": self.ad_variant_id,
            "scope": {"scope_id": self.scope.scope_id},
            "allocation_usd": amt,
        }


class ReservationBlockSpec(StrictModel):
    """Explicit or parsed specification for an indivisible reservation block."""

    scope_id: str
    ad_id: str
    price_usd: float
    unit_contribution_usd: Optional[float] = None
    incentive_already_netted: bool = False
    projected_outcomes: Optional[int] = None
    projected_primary_value: Optional[float | int] = None


class TestSpec(StrictModel):
    """Structured test cost and timing specification for feasibility checks."""

    __test__ = False

    per_arm_media_usd: Optional[float] = None
    num_arms: int = 2
    setup_fee_usd: float = 0.0
    total_cost_override_usd: Optional[float] = None
    start_date: Optional[date] = None
    recipients_per_arm: Optional[int] = None
    total_available_per_arm: Optional[int] = None
    daily_capacity_per_arm: Optional[int] = None
    review_days: int = 0
    result_needed_by: Optional[date] = None


class TestFeasibilityResult(StrictModel):
    """Deterministic budget and timeline feasibility result for a proposed test."""

    __test__ = False

    estimated_cost_usd: float
    available_for_test_usd: float
    shortfall_usd: float
    fits_budget: bool
    delivery_days: Optional[int] = None
    result_date: Optional[date] = None
    fits_deadline: Optional[bool] = None
    fits_sample_size: Optional[bool] = None
    is_feasible: bool


class CandidateEvaluation(StrictModel):
    """Audit record explaining why a (scope_id, ad_id) candidate was eligible or excluded."""

    scope_id: str
    ad_id: str
    eligible: bool
    rejection_reasons: tuple[str, ...] = ()
    effective_scope_cap_usd: Optional[float] = None
    effective_ad_cap_usd: Optional[float] = None
    effective_cap_usd: float = 0.0
    remaining_capacity: Optional[int] = None
    primary_value: Optional[float | int] = None
    secondary_value: Optional[float] = None
    rank_key: Optional[tuple[float, ...]] = None
    is_reservation_block: bool = False
    projected_outcomes: Optional[int] = None
    projected_net_value: Optional[float] = None


class AllocationPlan(StrictModel):
    """Complete deterministic allocation output for a marketing request."""

    case_id: str
    mode: Literal["standard", "reservation_exclusive"]
    allocations: tuple[AllocationItem, ...]
    unallocated_budget_usd: float
    candidates: tuple[CandidateEvaluation, ...]
    test_feasibility: Optional[TestFeasibilityResult] = None

    def to_allocations_json_dicts(self) -> list[dict[str, object]]:
        return [item.to_output_dict() for item in self.allocations]

    @property
    def unallocated_budget_output(self) -> int | float:
        return (
            int(self.unallocated_budget_usd)
            if float(self.unallocated_budget_usd).is_integer()
            else round(self.unallocated_budget_usd, 2)
        )

    @property
    def candidate_evaluations(self) -> tuple[CandidateEvaluation, ...]:
        """Backward-compatible alias for candidates."""
        return self.candidates


class AllocationOptions(StrictModel):
    """Optional structured overrides parsed from upstream rule/creative extractors."""

    per_ad_outcome_values: dict[str, float] = {}
    incentive_already_netted: Optional[bool] = None
    rank_net_value_per_dollar: Optional[bool] = None
    reservation_mode: Optional[bool] = None
    require_positive_net_value: Optional[bool] = None
    reservation_blocks: dict[tuple[str, str], ReservationBlockSpec] = {}
    blocked_scope_ads: set[tuple[str, str]] = set()
    blocked_ads: set[str] = set()
    test_spec: Optional[TestSpec] = None


def _parse_question_directives(
    request: MarketingRequest,
    resolved_limits: Mapping[tuple[str, str], ResolvedAdLimits],
) -> tuple[dict[str, float], bool, bool, bool, bool, dict[tuple[str, str], float]]:
    """Deterministically extract common economic and reservation directives from question & visible limits."""
    q = request.question
    per_ad_values: dict[str, float] = {}

    for match in _PER_AD_CONTRIB_RE.finditer(q):
        per_ad_values[match.group(2)] = float(match.group(1))
    for match in _EXTRA_AD_CONTRIB_RE.finditer(q):
        per_ad_values[match.group(2)] = float(match.group(1))

    limit_contribs: dict[tuple[str, str], float] = {}
    has_indivisible_limit = False
    for (scope_id, ad_id), lim_bundle in resolved_limits.items():
        if lim_bundle.active_limit is not None:
            reason = lim_bundle.active_limit.reason
            if _INDIVISIBLE_QUOTE_RE.search(reason):
                has_indivisible_limit = True
            m = _LIMIT_CONTRIB_RE.search(reason)
            if m:
                limit_contribs[(scope_id, ad_id)] = float(m.group(1))

    rank_per_dollar = bool(_NET_PER_DOLLAR_RE.search(q))
    reservation_mode = bool(_FULL_BLOCK_EXCLUSIVE_RE.search(q)) or has_indivisible_limit
    require_positive_nv = bool(_POSITIVE_NET_REQUIRED_RE.search(q)) or (
        request.objective == "net_value" and reservation_mode
    )
    incentive_netted = bool(_INCENTIVE_ALREADY_NETTED_RE.search(q))

    return (
        per_ad_values,
        rank_per_dollar,
        reservation_mode,
        require_positive_nv,
        incentive_netted,
        limit_contribs,
    )


def _compute_effective_caps(
    scope: CaseScope,
    request_budget_usd: float,
    limit_bundle: Optional[ResolvedAdLimits],
) -> tuple[float, Optional[float], float, Optional[int]]:
    """Compute (effective_scope_cap, effective_ad_cap, effective_pair_cap, remaining_capacity)."""
    scope_cap = (
        float(scope.max_spend_usd)
        if scope.max_spend_usd is not None
        else float(request_budget_usd)
    )
    ad_cap: Optional[float] = None
    rem_cap: Optional[int] = None

    if limit_bundle is not None and limit_bundle.active_limit is not None:
        active = limit_bundle.active_limit
        rem_cap = active.remaining_capacity
        if active.max_spend_usd is not None:
            ad_cap = float(active.max_spend_usd)
        if active.remaining_capacity == 0:
            ad_cap = 0.0 if ad_cap is None else min(ad_cap, 0.0)

    effective_cap = scope_cap
    if ad_cap is not None:
        effective_cap = min(effective_cap, ad_cap)
    effective_cap = max(0.0, effective_cap)
    return scope_cap, ad_cap, effective_cap, rem_cap


def _standard_rank_key(
    metric: ScopeAdMetrics,
    objective: Literal["cost_per_outcome", "net_value", "max_confirmed_outcomes"],
    rank_per_dollar: bool,
) -> tuple[float, ...]:
    """Build ascending sort key (lower tuple sorts earlier) for standard allocation."""
    p_val = float(metric.primary.value) if metric.primary.value is not None else 0.0
    spend = metric.spend_usd
    outcomes = float(metric.qualifying_outcomes or 0)

    if objective == "cost_per_outcome":
        # Minimize CPO; tie-break by more outcomes, then lower spend
        return (p_val, -outcomes, spend)

    if objective == "max_confirmed_outcomes":
        # Maximize outcomes; tie-break by higher outcomes per dollar, then lower spend
        eff = outcomes / spend if spend > 0 else 0.0
        return (-p_val, -eff, spend)

    # objective == "net_value"
    nv_per_dollar = p_val / spend if spend > 0 else 0.0
    if rank_per_dollar:
        return (-nv_per_dollar, -p_val, spend)
    return (-p_val, -nv_per_dollar, spend)


def evaluate_test_feasibility(
    test_spec: TestSpec,
    available_for_test_usd: float,
) -> TestFeasibilityResult:
    """Deterministically evaluate budget, sample size, and deadline feasibility of a proposed test."""
    if test_spec.total_cost_override_usd is not None:
        est_cost = round(float(test_spec.total_cost_override_usd), 2)
    else:
        if test_spec.per_arm_media_usd is None:
            raise ValueError(
                "TestSpec requires either total_cost_override_usd or per_arm_media_usd"
            )
        est_cost = round(
            test_spec.num_arms * float(test_spec.per_arm_media_usd)
            + float(test_spec.setup_fee_usd),
            2,
        )

    avail = round(float(available_for_test_usd), 2)
    shortfall = round(max(0.0, est_cost - avail), 2)
    fits_budget = avail >= est_cost

    fits_sample_size: Optional[bool] = None
    if (
        test_spec.recipients_per_arm is not None
        and test_spec.total_available_per_arm is not None
    ):
        fits_sample_size = (
            test_spec.recipients_per_arm <= test_spec.total_available_per_arm
        )

    delivery_days: Optional[int] = None
    result_date: Optional[date] = None
    fits_deadline: Optional[bool] = None
    if (
        test_spec.start_date is not None
        and test_spec.recipients_per_arm is not None
        and test_spec.daily_capacity_per_arm is not None
        and test_spec.daily_capacity_per_arm > 0
    ):
        delivery_days = math.ceil(
            test_spec.recipients_per_arm / test_spec.daily_capacity_per_arm
        )
        result_date = test_spec.start_date + timedelta(
            days=delivery_days + test_spec.review_days
        )
        if test_spec.result_needed_by is not None:
            fits_deadline = result_date <= test_spec.result_needed_by

    is_feasible = fits_budget
    if fits_sample_size is False:
        is_feasible = False
    if fits_deadline is False:
        is_feasible = False

    return TestFeasibilityResult(
        estimated_cost_usd=est_cost,
        available_for_test_usd=avail,
        shortfall_usd=shortfall,
        fits_budget=fits_budget,
        delivery_days=delivery_days,
        result_date=result_date,
        fits_deadline=fits_deadline,
        fits_sample_size=fits_sample_size,
        is_feasible=is_feasible,
    )


def _evaluate_reservation_block(
    metric: ScopeAdMetrics,
    request: MarketingRequest,
    block_price: float,
    unit_contribution_usd: Optional[float],
    incentive_already_netted: bool,
) -> tuple[Optional[int], Optional[float]]:
    """Project whole outcomes and projected objective value for an indivisible block."""
    if metric.spend_usd <= 0 or metric.qualifying_outcomes is None:
        return None, None
    projected_outcomes = math.floor(
        block_price * (metric.qualifying_outcomes / metric.spend_usd)
    )
    if request.objective == "max_confirmed_outcomes":
        return projected_outcomes, float(projected_outcomes)
    if request.objective == "cost_per_outcome":
        if projected_outcomes <= 0:
            return projected_outcomes, None
        return projected_outcomes, round(block_price / projected_outcomes, 2)

    # net_value
    if unit_contribution_usd is None:
        return projected_outcomes, None
    incentive = 0.0 if incentive_already_netted else (request.incentive_cost_usd or 0.0)
    net_unit = unit_contribution_usd - incentive
    projected_nv = round(projected_outcomes * net_unit - block_price, 2)
    return projected_outcomes, projected_nv


def allocate_case(
    store: DataStore,
    case_id: str,
    snapshot: Optional[TemporalCaseSnapshot] = None,
    metrics_bundle: Optional[CaseMetricsBundle] = None,
    options: Optional[AllocationOptions] = None,
) -> AllocationPlan:
    """Deterministically select eligible ads/scopes and allocate budget under all caps and constraints."""
    request = store.get_request_by_case_id(case_id)
    if request is None:
        raise KeyError(f"Unknown case_id: {case_id!r}")

    snap = snapshot or build_temporal_case_snapshot(store, case_id)
    opts = options or AllocationOptions()

    (
        parsed_ad_values,
        parsed_rank_per_dollar,
        parsed_reservation_mode,
        parsed_require_pos_nv,
        parsed_inc_netted,
        limit_contribs,
    ) = _parse_question_directives(request, snap.ad_limits_by_key)

    merged_ad_values = {**parsed_ad_values, **opts.per_ad_outcome_values}
    incentive_netted = (
        opts.incentive_already_netted
        if opts.incentive_already_netted is not None
        else parsed_inc_netted
    )
    rank_per_dollar = (
        opts.rank_net_value_per_dollar
        if opts.rank_net_value_per_dollar is not None
        else parsed_rank_per_dollar
    )
    reservation_mode = (
        opts.reservation_mode
        if opts.reservation_mode is not None
        else (parsed_reservation_mode or bool(opts.reservation_blocks))
    )
    require_positive_nv = (
        opts.require_positive_net_value
        if opts.require_positive_net_value is not None
        else parsed_require_pos_nv
    )

    incentive_override = 0.0 if incentive_netted else None
    bundle = metrics_bundle or compute_case_metrics(
        store,
        case_id,
        snapshot=snap,
        per_ad_outcome_values=merged_ad_values or None,
        incentive_cost_override_usd=incentive_override,
    )

    scopes_by_id = {s.scope_id: s for s in store.get_scopes_by_case_id(case_id)}
    budget = float(request.budget_usd)

    evaluations: list[CandidateEvaluation] = []
    eligible_pairs: list[
        tuple[tuple[float, ...], ScopeAdMetrics, float, Optional[int], Optional[float]]
    ] = []

    for metric in bundle.scope_ad_metrics:
        scope = scopes_by_id.get(metric.scope_id)
        reasons: list[str] = []

        if scope is None:
            reasons.append("scope_not_found")
        elif scope.eligible is not True:
            reasons.append("scope_ineligible")

        if metric.ad_id in opts.blocked_ads or (metric.scope_id, metric.ad_id) in opts.blocked_scope_ads:
            reasons.append("creative_or_campaign_restriction")

        if metric.secondary.status != "confirmed":
            reasons.append(f"secondary_status_{metric.secondary.status}")
        elif metric.secondary.meets_limit is not True:
            reasons.append("secondary_limit_failed")

        acceptable_primary = (
            ("confirmed", "projected")
            if reservation_mode
            else ("confirmed",)
        )
        if metric.primary.status not in acceptable_primary:
            reasons.append(f"primary_status_{metric.primary.status}")

        lim_bundle = snap.ad_limits_by_key.get((metric.scope_id, metric.ad_id))
        if scope is not None:
            scope_cap, ad_cap, eff_cap, rem_cap = _compute_effective_caps(
                scope, budget, lim_bundle
            )
        else:
            scope_cap, ad_cap, eff_cap, rem_cap = 0.0, None, 0.0, None

        if eff_cap <= 0:
            reasons.append("zero_effective_capacity")

        if reservation_mode:
            res_spec = opts.reservation_blocks.get((metric.scope_id, metric.ad_id))
            block_price = res_spec.price_usd if res_spec is not None else eff_cap
            if block_price <= 0:
                reasons.append("zero_reservation_price")
            elif block_price > budget:
                reasons.append("exceeds_total_budget")
            elif block_price > scope_cap:
                reasons.append("exceeds_scope_cap")

            unit_contrib = (
                res_spec.unit_contribution_usd
                if res_spec and res_spec.unit_contribution_usd is not None
                else merged_ad_values.get(
                    metric.ad_id,
                    limit_contribs.get((metric.scope_id, metric.ad_id), request.outcome_value_usd),
                )
            )
            block_netted = (
                res_spec.incentive_already_netted if res_spec is not None else incentive_netted
            )
            if res_spec is not None and res_spec.projected_outcomes is not None and res_spec.projected_primary_value is not None:
                proj_out = res_spec.projected_outcomes
                proj_val = float(res_spec.projected_primary_value)
            else:
                proj_out, proj_val = _evaluate_reservation_block(
                    metric=metric,
                    request=request,
                    block_price=block_price,
                    unit_contribution_usd=unit_contrib,
                    incentive_already_netted=block_netted,
                )

            if proj_val is None:
                reasons.append("missing_projection_inputs")
            elif request.objective == "net_value" and require_positive_nv and proj_val <= 0:
                reasons.append("non_positive_net_value")
            elif request.objective == "max_confirmed_outcomes" and proj_val <= 0:
                reasons.append("zero_projected_outcomes")

            is_elig = len(reasons) == 0
            if is_elig and proj_val is not None:
                if request.objective == "cost_per_outcome":
                    rkey = (proj_val, -float(proj_out or 0), block_price)
                else:
                    rkey = (-proj_val, -float(proj_out or 0), block_price)
            else:
                rkey = None

            evaluations.append(
                CandidateEvaluation(
                    scope_id=metric.scope_id,
                    ad_id=metric.ad_id,
                    eligible=is_elig,
                    rejection_reasons=tuple(reasons),
                    effective_scope_cap_usd=scope_cap,
                    effective_ad_cap_usd=ad_cap,
                    effective_cap_usd=block_price if block_price > 0 else eff_cap,
                    remaining_capacity=rem_cap,
                    primary_value=proj_val if proj_val is not None else metric.primary.value,
                    secondary_value=metric.secondary.value,
                    rank_key=rkey,
                    is_reservation_block=True,
                    projected_outcomes=proj_out,
                    projected_net_value=proj_val if request.objective == "net_value" else None,
                )
            )
            if is_elig and rkey is not None:
                eligible_pairs.append((rkey, metric, block_price, proj_out, proj_val))
        else:
            if metric.primary.value is None:
                reasons.append("missing_primary_value")
            elif request.objective == "net_value" and require_positive_nv and float(metric.primary.value) <= 0:
                reasons.append("non_positive_net_value")

            is_elig = len(reasons) == 0
            rkey = (
                _standard_rank_key(metric, request.objective, rank_per_dollar)
                if is_elig
                else None
            )
            evaluations.append(
                CandidateEvaluation(
                    scope_id=metric.scope_id,
                    ad_id=metric.ad_id,
                    eligible=is_elig,
                    rejection_reasons=tuple(reasons),
                    effective_scope_cap_usd=scope_cap,
                    effective_ad_cap_usd=ad_cap,
                    effective_cap_usd=eff_cap,
                    remaining_capacity=rem_cap,
                    primary_value=metric.primary.value,
                    secondary_value=metric.secondary.value,
                    rank_key=rkey,
                    is_reservation_block=False,
                )
            )
            if is_elig and rkey is not None:
                eligible_pairs.append((rkey, metric, eff_cap, None, None))

    # Deterministic ranking + tie-breaking on (rank_key, scope_id, ad_id)
    eligible_pairs.sort(key=lambda item: (item[0], item[1].scope_id, item[1].ad_id))

    allocations: list[AllocationItem] = []
    remaining_budget = budget

    if reservation_mode:
        if eligible_pairs:
            _, best_metric, block_price, _, _ = eligible_pairs[0]
            if block_price <= remaining_budget:
                allocations.append(
                    AllocationItem(
                        ad_variant_id=best_metric.ad_id,
                        scope=ScopeRef(scope_id=best_metric.scope_id),
                        allocation_usd=round(block_price, 2),
                    )
                )
                remaining_budget = round(remaining_budget - block_price, 2)
        mode: Literal["standard", "reservation_exclusive"] = "reservation_exclusive"
    else:
        scope_remaining: dict[str, float] = {
            sid: (
                float(sc.max_spend_usd)
                if sc.max_spend_usd is not None
                else budget
            )
            for sid, sc in scopes_by_id.items()
        }
        for _, metric, pair_cap, _, _ in eligible_pairs:
            if remaining_budget <= 0:
                break
            sc_rem = scope_remaining.get(metric.scope_id, 0.0)
            alloc_amt = round(min(remaining_budget, sc_rem, pair_cap), 2)
            if alloc_amt <= 0:
                continue
            allocations.append(
                AllocationItem(
                    ad_variant_id=metric.ad_id,
                    scope=ScopeRef(scope_id=metric.scope_id),
                    allocation_usd=alloc_amt,
                )
            )
            remaining_budget = round(remaining_budget - alloc_amt, 2)
            scope_remaining[metric.scope_id] = round(sc_rem - alloc_amt, 2)
        mode = "standard"

    unallocated = round(max(0.0, remaining_budget), 2)
    test_feasibility = (
        evaluate_test_feasibility(opts.test_spec, available_for_test_usd=unallocated)
        if opts.test_spec is not None
        else None
    )

    return AllocationPlan(
        case_id=case_id,
        mode=mode,
        allocations=tuple(allocations),
        unallocated_budget_usd=unallocated,
        candidates=tuple(evaluations),
        test_feasibility=test_feasibility,
    )
