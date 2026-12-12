"""Phase 3: Deterministic metrics engine over cutoff-filtered TemporalCaseSnapshot records."""

from __future__ import annotations

from collections import defaultdict
from datetime import date
from typing import Literal, Mapping, Optional

from .data_store import DataStore
from .models import DeliveryRecord, MarketingRequest, StrictModel
from .temporal import (
    ReportStatus,
    ResolvedOutcomeReport,
    ResolvedSecondaryReport,
    TemporalCaseSnapshot,
    build_temporal_case_snapshot,
)

PrimaryStatus = Literal["confirmed", "pending", "unavailable", "partial_window", "projected"]


class PrimaryMetricResult(StrictModel):
    """Structured primary metric output aligned with output_json.md."""

    name: str
    value: Optional[float | int] = None
    unit: Literal["USD", "count"]
    status: PrimaryStatus


class SecondaryMetricResult(StrictModel):
    """Structured secondary metric output aligned with output_json.md."""

    name: str
    value: Optional[float] = None
    unit: Literal["percent"] = "percent"
    status: ReportStatus
    operator: Literal["<=", ">="]
    limit: float
    meets_limit: Optional[bool] = None
    numerator: Optional[int] = None
    denominator: Optional[int] = None


class DeliveryMetrics(StrictModel):
    """Calculated primary and secondary metrics for a single delivery_id."""

    delivery_id: str
    scope_id: str
    ad_id: str
    spend_usd: float
    qualifying_outcomes: Optional[int] = None
    primary: PrimaryMetricResult
    secondary: SecondaryMetricResult
    outcome_report_id: Optional[str] = None
    secondary_report_id: Optional[str] = None
    settles_on: Optional[date] = None
    settles_before_deadline: Optional[bool] = None


class ScopeAdMetrics(StrictModel):
    """Pooled (or single-delivery) metrics for a (scope_id, ad_id) pair."""

    scope_id: str
    ad_id: str
    delivery_ids: tuple[str, ...]
    spend_usd: float
    qualifying_outcomes: Optional[int] = None
    primary: PrimaryMetricResult
    secondary: SecondaryMetricResult
    deliveries: tuple[DeliveryMetrics, ...]
    outcome_report_ids: tuple[str, ...] = ()
    secondary_report_ids: tuple[str, ...] = ()


class ABArmMetrics(StrictModel):
    """Pooled metrics for one arm of a visible A/B comparison."""

    comparison_id: str
    arm_id: str
    delivery_ids: tuple[str, ...]
    scope_ids: tuple[str, ...]
    ad_ids: tuple[str, ...]
    spend_usd: float
    qualifying_outcomes: Optional[int] = None
    primary: PrimaryMetricResult
    secondary: SecondaryMetricResult
    deliveries: tuple[DeliveryMetrics, ...]
    assignment_method: str
    changed_element: str
    held_fixed: str


class ABComparisonMetrics(StrictModel):
    """Metrics across all arms of a visible A/B comparison."""

    comparison_id: str
    arms: tuple[ABArmMetrics, ...]
    reported_on: date


class CaseMetricsBundle(StrictModel):
    """Complete deterministic metrics calculated for a case from its TemporalCaseSnapshot."""

    case_id: str
    scope_ad_metrics: tuple[ScopeAdMetrics, ...]
    ab_comparisons: tuple[ABComparisonMetrics, ...] = ()

    def get_scope_ad(self, scope_id: str, ad_id: str) -> Optional[ScopeAdMetrics]:
        for item in self.scope_ad_metrics:
            if item.scope_id == scope_id and item.ad_id == ad_id:
                return item
        return None


def _evaluate_secondary_constraint(
    value: float,
    operator: Literal["<=", ">="],
    limit: float,
) -> bool:
    """Evaluate secondary metric constraint, preserving exact boundary equality."""
    if operator == "<=":
        return value <= limit
    return value >= limit


def compute_primary_metric(
    objective: Literal["cost_per_outcome", "net_value", "max_confirmed_outcomes"],
    spend_usd: float,
    qualifying_outcomes: Optional[int],
    outcome_status: ReportStatus,
    outcome_value_usd: Optional[float] = None,
    incentive_cost_usd: Optional[float] = None,
) -> PrimaryMetricResult:
    """Compute primary metric value, unit, and status from resolved outcome data."""
    unit: Literal["USD", "count"] = (
        "count" if objective == "max_confirmed_outcomes" else "USD"
    )

    if outcome_status in ("pending", "unavailable") or qualifying_outcomes is None:
        return PrimaryMetricResult(
            name=objective,
            value=None,
            unit=unit,
            status=outcome_status,
        )

    if objective == "max_confirmed_outcomes":
        return PrimaryMetricResult(
            name=objective,
            value=int(qualifying_outcomes),
            unit="count",
            status=outcome_status,
        )

    if objective == "cost_per_outcome":
        if qualifying_outcomes <= 0:
            return PrimaryMetricResult(
                name=objective,
                value=None,
                unit="USD",
                status="unavailable",
            )
        return PrimaryMetricResult(
            name=objective,
            value=round(spend_usd / qualifying_outcomes, 2),
            unit="USD",
            status=outcome_status,
        )

    # objective == "net_value"
    if outcome_value_usd is None:
        return PrimaryMetricResult(
            name=objective,
            value=None,
            unit="USD",
            status="unavailable",
        )
    net_unit_value = outcome_value_usd - (incentive_cost_usd or 0.0)
    net_val = round(qualifying_outcomes * net_unit_value - spend_usd, 2)
    return PrimaryMetricResult(
        name=objective,
        value=net_val,
        unit="USD",
        status=outcome_status,
    )


def compute_secondary_metric(
    metric_name: str,
    operator: Literal["<=", ">="],
    limit: float,
    resolved: ResolvedSecondaryReport,
) -> SecondaryMetricResult:
    """Compute secondary metric percentage and constraint check from a ResolvedSecondaryReport."""
    if resolved.status in ("pending", "unavailable"):
        return SecondaryMetricResult(
            name=metric_name,
            value=None,
            unit="percent",
            status=resolved.status,
            operator=operator,
            limit=limit,
            meets_limit=None,
            numerator=resolved.numerator,
            denominator=resolved.denominator,
        )

    assert resolved.numerator is not None
    assert resolved.denominator is not None and resolved.denominator > 0
    rate_pct = round(100.0 * resolved.numerator / resolved.denominator, 2)

    if resolved.status == "partial_window":
        return SecondaryMetricResult(
            name=metric_name,
            value=rate_pct,
            unit="percent",
            status="partial_window",
            operator=operator,
            limit=limit,
            meets_limit=None,
            numerator=resolved.numerator,
            denominator=resolved.denominator,
        )

    return SecondaryMetricResult(
        name=metric_name,
        value=rate_pct,
        unit="percent",
        status="confirmed",
        operator=operator,
        limit=limit,
        meets_limit=_evaluate_secondary_constraint(rate_pct, operator, limit),
        numerator=resolved.numerator,
        denominator=resolved.denominator,
    )


def compute_delivery_metrics(
    delivery: DeliveryRecord,
    request: MarketingRequest,
    resolved_outcome: ResolvedOutcomeReport,
    resolved_secondary: ResolvedSecondaryReport,
    outcome_value_usd: Optional[float] = None,
    incentive_cost_usd: Optional[float] = None,
) -> DeliveryMetrics:
    """Compute primary and secondary metrics for a single delivery_id."""
    effective_value = (
        outcome_value_usd if outcome_value_usd is not None else request.outcome_value_usd
    )
    effective_incentive = (
        incentive_cost_usd
        if incentive_cost_usd is not None
        else request.incentive_cost_usd
    )

    primary = compute_primary_metric(
        objective=request.objective,
        spend_usd=delivery.spend_usd,
        qualifying_outcomes=resolved_outcome.count,
        outcome_status=resolved_outcome.status,
        outcome_value_usd=effective_value,
        incentive_cost_usd=effective_incentive,
    )
    secondary = compute_secondary_metric(
        metric_name=request.secondary_metric,
        operator=request.secondary_operator,
        limit=request.secondary_limit_pct,
        resolved=resolved_secondary,
    )

    return DeliveryMetrics(
        delivery_id=delivery.delivery_id,
        scope_id=delivery.scope_id,
        ad_id=delivery.ad_id,
        spend_usd=round(delivery.spend_usd, 2),
        qualifying_outcomes=resolved_outcome.count,
        primary=primary,
        secondary=secondary,
        outcome_report_id=(
            resolved_outcome.report.report_id if resolved_outcome.report else None
        ),
        secondary_report_id=(
            resolved_secondary.report.report_id if resolved_secondary.report else None
        ),
        settles_on=resolved_secondary.settles_on or resolved_outcome.settles_on,
        settles_before_deadline=(
            resolved_secondary.settles_before_deadline
            if resolved_secondary.settles_before_deadline is not None
            else resolved_outcome.settles_before_deadline
        ),
    )


def _aggregate_outcome_status(statuses: list[ReportStatus]) -> ReportStatus:
    """Combine outcome statuses across pooled deliveries conservatively."""
    if any(s == "unavailable" for s in statuses):
        return "unavailable"
    if any(s == "pending" for s in statuses):
        return "pending"
    if any(s == "partial_window" for s in statuses):
        return "partial_window"
    return "confirmed"


def _pool_primary_and_secondary(
    deliveries: list[DeliveryMetrics],
    outcome_statuses: list[ReportStatus],
    request: MarketingRequest,
    outcome_value_usd: Optional[float] = None,
    incentive_cost_usd: Optional[float] = None,
) -> tuple[float, Optional[int], PrimaryMetricResult, SecondaryMetricResult]:
    """Pool spend, outcomes, and secondary numerators/denominators across deliveries."""
    if not deliveries:
        raise ValueError("Cannot pool an empty list of deliveries")

    if len(deliveries) == 1:
        d = deliveries[0]
        return d.spend_usd, d.qualifying_outcomes, d.primary, d.secondary

    total_spend = round(sum(d.spend_usd for d in deliveries), 2)
    agg_out_status = _aggregate_outcome_status(outcome_statuses)
    if agg_out_status in ("unavailable", "pending") or any(
        d.qualifying_outcomes is None for d in deliveries
    ):
        total_outcomes: Optional[int] = None
    else:
        total_outcomes = sum(
            d.qualifying_outcomes for d in deliveries if d.qualifying_outcomes is not None
        )

    effective_value = (
        outcome_value_usd if outcome_value_usd is not None else request.outcome_value_usd
    )
    effective_incentive = (
        incentive_cost_usd
        if incentive_cost_usd is not None
        else request.incentive_cost_usd
    )
    primary = compute_primary_metric(
        objective=request.objective,
        spend_usd=total_spend,
        qualifying_outcomes=total_outcomes,
        outcome_status=agg_out_status,
        outcome_value_usd=effective_value,
        incentive_cost_usd=effective_incentive,
    )

    sec_statuses = [d.secondary.status for d in deliveries]
    if any(s == "unavailable" for s in sec_statuses):
        secondary = SecondaryMetricResult(
            name=request.secondary_metric,
            value=None,
            unit="percent",
            status="unavailable",
            operator=request.secondary_operator,
            limit=request.secondary_limit_pct,
            meets_limit=None,
            numerator=None,
            denominator=None,
        )
    elif any(s == "pending" for s in sec_statuses) or any(
        d.secondary.numerator is None or d.secondary.denominator is None
        for d in deliveries
    ):
        known_den = [d.secondary.denominator for d in deliveries]
        total_den = sum(x for x in known_den if x is not None) if all(
            x is not None for x in known_den
        ) else None
        secondary = SecondaryMetricResult(
            name=request.secondary_metric,
            value=None,
            unit="percent",
            status="pending",
            operator=request.secondary_operator,
            limit=request.secondary_limit_pct,
            meets_limit=None,
            numerator=None,
            denominator=total_den,
        )
    else:
        total_num = sum(
            d.secondary.numerator for d in deliveries if d.secondary.numerator is not None
        )
        total_den = sum(
            d.secondary.denominator for d in deliveries if d.secondary.denominator is not None
        )
        if total_den <= 0:
            secondary = SecondaryMetricResult(
                name=request.secondary_metric,
                value=None,
                unit="percent",
                status="unavailable",
                operator=request.secondary_operator,
                limit=request.secondary_limit_pct,
                meets_limit=None,
                numerator=total_num,
                denominator=total_den,
            )
        else:
            rate_pct = round(100.0 * total_num / total_den, 2)
            if any(s == "partial_window" for s in sec_statuses):
                secondary = SecondaryMetricResult(
                    name=request.secondary_metric,
                    value=rate_pct,
                    unit="percent",
                    status="partial_window",
                    operator=request.secondary_operator,
                    limit=request.secondary_limit_pct,
                    meets_limit=None,
                    numerator=total_num,
                    denominator=total_den,
                )
            else:
                secondary = SecondaryMetricResult(
                    name=request.secondary_metric,
                    value=rate_pct,
                    unit="percent",
                    status="confirmed",
                    operator=request.secondary_operator,
                    limit=request.secondary_limit_pct,
                    meets_limit=_evaluate_secondary_constraint(
                        rate_pct, request.secondary_operator, request.secondary_limit_pct
                    ),
                    numerator=total_num,
                    denominator=total_den,
                )

    return total_spend, total_outcomes, primary, secondary


def _resolve_missing_outcome(
    snapshot: TemporalCaseSnapshot,
    delivery_id: str,
    event: str,
) -> ResolvedOutcomeReport:
    return snapshot.outcome_reports_by_key.get(
        (delivery_id, event),
        ResolvedOutcomeReport(
            delivery_id=delivery_id,
            event=event,
            status="unavailable",
            is_missing=True,
        ),
    )


def _resolve_missing_secondary(
    snapshot: TemporalCaseSnapshot,
    delivery_id: str,
    metric: str,
) -> ResolvedSecondaryReport:
    return snapshot.secondary_reports_by_key.get(
        (delivery_id, metric),
        ResolvedSecondaryReport(
            delivery_id=delivery_id,
            metric=metric,
            status="unavailable",
            is_missing=True,
        ),
    )


def compute_case_metrics(
    store: DataStore,
    case_id: str,
    snapshot: Optional[TemporalCaseSnapshot] = None,
    per_ad_outcome_values: Optional[Mapping[str, float]] = None,
    incentive_cost_override_usd: Optional[float] = None,
) -> CaseMetricsBundle:
    """Calculate pooled (scope_id, ad_id) and A/B arm metrics strictly from TemporalCaseSnapshot."""
    request = store.get_request_by_case_id(case_id)
    if request is None:
        raise KeyError(f"Unknown case_id: {case_id!r}")

    snap = snapshot or build_temporal_case_snapshot(store, case_id)
    if snap.case_id != case_id:
        raise ValueError(
            f"Snapshot case_id {snap.case_id!r} does not match requested {case_id!r}"
        )

    deliveries = store.get_deliveries_by_case_id(case_id)
    delivery_metrics_by_id: dict[str, DeliveryMetrics] = {}
    outcome_status_by_delivery_id: dict[str, ReportStatus] = {}
    grouped_sa: dict[tuple[str, str], list[DeliveryMetrics]] = defaultdict(list)

    for delivery in deliveries:
        res_out = _resolve_missing_outcome(
            snap, delivery.delivery_id, request.success_event
        )
        res_sec = _resolve_missing_secondary(
            snap, delivery.delivery_id, request.secondary_metric
        )
        ad_val = (
            per_ad_outcome_values.get(delivery.ad_id)
            if per_ad_outcome_values is not None
            else None
        )
        dm = compute_delivery_metrics(
            delivery=delivery,
            request=request,
            resolved_outcome=res_out,
            resolved_secondary=res_sec,
            outcome_value_usd=ad_val,
            incentive_cost_usd=incentive_cost_override_usd,
        )
        delivery_metrics_by_id[delivery.delivery_id] = dm
        outcome_status_by_delivery_id[delivery.delivery_id] = res_out.status
        grouped_sa[(delivery.scope_id, delivery.ad_id)].append(dm)

    scope_ad_results: list[ScopeAdMetrics] = []
    for (scope_id, ad_id), group in grouped_sa.items():
        group_sorted = sorted(group, key=lambda d: d.delivery_id)
        statuses = [outcome_status_by_delivery_id[d.delivery_id] for d in group_sorted]
        ad_val = (
            per_ad_outcome_values.get(ad_id)
            if per_ad_outcome_values is not None
            else None
        )
        spend, outcomes, primary, secondary = _pool_primary_and_secondary(
            deliveries=group_sorted,
            outcome_statuses=statuses,
            request=request,
            outcome_value_usd=ad_val,
            incentive_cost_usd=incentive_cost_override_usd,
        )
        scope_ad_results.append(
            ScopeAdMetrics(
                scope_id=scope_id,
                ad_id=ad_id,
                delivery_ids=tuple(d.delivery_id for d in group_sorted),
                spend_usd=spend,
                qualifying_outcomes=outcomes,
                primary=primary,
                secondary=secondary,
                deliveries=tuple(group_sorted),
                outcome_report_ids=tuple(
                    d.outcome_report_id for d in group_sorted if d.outcome_report_id
                ),
                secondary_report_ids=tuple(
                    d.secondary_report_id for d in group_sorted if d.secondary_report_id
                ),
            )
        )

    # Compute A/B arm metrics from strictly visible snap.ab_tests
    ab_by_comp: dict[str, list] = defaultdict(list)
    for rec in snap.ab_tests:
        ab_by_comp[rec.comparison_id].append(rec)

    ab_results: list[ABComparisonMetrics] = []
    for comp_id in sorted(ab_by_comp.keys()):
        comp_recs = ab_by_comp[comp_id]
        by_arm: dict[str, list] = defaultdict(list)
        for rec in comp_recs:
            by_arm[rec.arm_id].append(rec)

        arm_metrics: list[ABArmMetrics] = []
        for arm_id in sorted(by_arm.keys()):
            arm_recs = sorted(by_arm[arm_id], key=lambda r: r.delivery_id)
            arm_deliveries: list[DeliveryMetrics] = []
            arm_statuses: list[ReportStatus] = []
            for rec in arm_recs:
                dm = delivery_metrics_by_id.get(rec.delivery_id)
                if dm is None:
                    delivery = store.get_delivery(rec.delivery_id)
                    if delivery is None:
                        continue
                    res_out = _resolve_missing_outcome(
                        snap, delivery.delivery_id, request.success_event
                    )
                    res_sec = _resolve_missing_secondary(
                        snap, delivery.delivery_id, request.secondary_metric
                    )
                    ad_val = (
                        per_ad_outcome_values.get(delivery.ad_id)
                        if per_ad_outcome_values is not None
                        else None
                    )
                    dm = compute_delivery_metrics(
                        delivery=delivery,
                        request=request,
                        resolved_outcome=res_out,
                        resolved_secondary=res_sec,
                        outcome_value_usd=ad_val,
                        incentive_cost_usd=incentive_cost_override_usd,
                    )
                    arm_statuses.append(res_out.status)
                else:
                    arm_statuses.append(outcome_status_by_delivery_id[rec.delivery_id])
                arm_deliveries.append(dm)

            if not arm_deliveries:
                continue

            ad_ids_in_arm = {d.ad_id for d in arm_deliveries}
            arm_ad_val = None
            if per_ad_outcome_values is not None and len(ad_ids_in_arm) == 1:
                only_ad = next(iter(ad_ids_in_arm))
                arm_ad_val = per_ad_outcome_values.get(only_ad)

            spend, outcomes, primary, secondary = _pool_primary_and_secondary(
                deliveries=arm_deliveries,
                outcome_statuses=arm_statuses,
                request=request,
                outcome_value_usd=arm_ad_val,
                incentive_cost_usd=incentive_cost_override_usd,
            )
            first = arm_recs[0]
            arm_metrics.append(
                ABArmMetrics(
                    comparison_id=comp_id,
                    arm_id=arm_id,
                    delivery_ids=tuple(d.delivery_id for d in arm_deliveries),
                    scope_ids=tuple(sorted({d.scope_id for d in arm_deliveries})),
                    ad_ids=tuple(sorted(ad_ids_in_arm)),
                    spend_usd=spend,
                    qualifying_outcomes=outcomes,
                    primary=primary,
                    secondary=secondary,
                    deliveries=tuple(arm_deliveries),
                    assignment_method=first.assignment_method,
                    changed_element=first.changed_element,
                    held_fixed=first.held_fixed,
                )
            )

        if arm_metrics:
            ab_results.append(
                ABComparisonMetrics(
                    comparison_id=comp_id,
                    arms=tuple(arm_metrics),
                    reported_on=max(r.reported_on for r in comp_recs),
                )
            )

    return CaseMetricsBundle(
        case_id=case_id,
        scope_ad_metrics=tuple(scope_ad_results),
        ab_comparisons=tuple(ab_results),
    )
