"""Phase 2: Strict as_of temporal filtering, restatement resolution, and status classification."""

from __future__ import annotations

import re
from collections import defaultdict
from datetime import date, timedelta
from typing import Iterable, Literal, Optional

from .data_store import DataStore
from .models import (
    ABTestRecord,
    AdLimit,
    OutcomeReport,
    SecondaryReport,
    StrictModel,
    VideoSegmentMetric,
)

ReportStatus = Literal["confirmed", "pending", "unavailable", "partial_window"]

_TRAILING_INT_RE = re.compile(r"^(.*?)(\d+)$")
_SIGNED_RECONCILIATION_RE = re.compile(
    r"(signed review|signed seven-day reconciliation|signed return reconciliation|"
    r"final unique qualifying outcomes)",
    re.IGNORECASE,
)
_PARTIAL_DEFINITION_RE = re.compile(
    r"(final day is a partial export|final day is incomplete|partial window|provisional)",
    re.IGNORECASE,
)


def _id_sort_key(identifier: str) -> tuple[str, int, str]:
    """Provide a deterministic natural tie-breaker for report/limit IDs."""
    match = _TRAILING_INT_RE.match(identifier)
    if match:
        return (match.group(1), int(match.group(2)), identifier)
    return (identifier, 0, identifier)


def check_settles_before_deadline(
    settles_on: Optional[date],
    decision_deadline: Optional[date],
) -> Optional[bool]:
    """Return whether a pending report is expected to settle on or before decision_deadline."""
    if settles_on is None or decision_deadline is None:
        return None
    return settles_on <= decision_deadline


def _is_partial_outcome_definition(measurement_definition: Optional[str]) -> bool:
    """Detect provisional or partial-window markers in outcome measurement_definition."""
    if not measurement_definition:
        return False
    if _SIGNED_RECONCILIATION_RE.search(measurement_definition):
        return False
    return bool(_PARTIAL_DEFINITION_RE.search(measurement_definition))


class ResolvedOutcomeReport(StrictModel):
    """Latest visible outcome report snapshot for a (delivery_id, event) pair at as_of."""

    delivery_id: str
    event: str
    status: ReportStatus
    report: Optional[OutcomeReport] = None
    count: Optional[int] = None
    is_confirmed_zero: bool = False
    is_missing: bool = False
    settles_on: Optional[date] = None
    settles_before_deadline: Optional[bool] = None
    restatement_count: int = 0


class ResolvedSecondaryReport(StrictModel):
    """Latest visible secondary report snapshot for a (delivery_id, metric) pair at as_of."""

    delivery_id: str
    metric: str
    status: ReportStatus
    report: Optional[SecondaryReport] = None
    numerator: Optional[int] = None
    denominator: Optional[int] = None
    is_confirmed_zero: bool = False
    is_missing: bool = False
    settles_on: Optional[date] = None
    settles_before_deadline: Optional[bool] = None
    restatement_count: int = 0


class ResolvedAdLimits(StrictModel):
    """Visible ad-limit state for a (scope_id, ad_id) pair at as_of."""

    scope_id: str
    ad_id: str
    active_limit: Optional[AdLimit] = None
    advisory_future_limits: tuple[AdLimit, ...] = ()
    visible_history: tuple[AdLimit, ...] = ()


class TemporalCaseSnapshot(StrictModel):
    """All evidence visible for a case_id strictly filtered by request.as_of."""

    case_id: str
    as_of: date
    decision_deadline: date
    outcome_reports_by_key: dict[tuple[str, str], ResolvedOutcomeReport]
    secondary_reports_by_key: dict[tuple[str, str], ResolvedSecondaryReport]
    ad_limits_by_key: dict[tuple[str, str], ResolvedAdLimits]
    ab_tests: tuple[ABTestRecord, ...] = ()
    video_segments_by_delivery_id: dict[str, tuple[VideoSegmentMetric, ...]]


# --- 1. Strict as_of visibility filters ---


def filter_outcome_reports_as_of(
    reports: Iterable[OutcomeReport],
    as_of: date,
) -> list[OutcomeReport]:
    """Keep only outcome_reports published on or before as_of."""
    return [rep for rep in reports if rep.reported_on <= as_of]


def filter_secondary_reports_as_of(
    reports: Iterable[SecondaryReport],
    as_of: date,
) -> list[SecondaryReport]:
    """Keep only secondary_reports published on or before as_of."""
    return [rep for rep in reports if rep.reported_on <= as_of]


def filter_ad_limits_as_of(
    limits: Iterable[AdLimit],
    as_of: date,
) -> list[AdLimit]:
    """Keep only ad_limits published on or before as_of."""
    return [lim for lim in limits if lim.reported_on <= as_of]


def filter_ab_tests_as_of(
    records: Iterable[ABTestRecord],
    as_of: date,
) -> list[ABTestRecord]:
    """Keep only ab_tests records published on or before as_of."""
    return [rec for rec in records if rec.reported_on <= as_of]


def filter_video_segments_as_of(
    segments: Iterable[VideoSegmentMetric],
    as_of: date,
) -> list[VideoSegmentMetric]:
    """Keep only video_segment_metrics published on or before as_of."""
    return [seg for seg in segments if seg.reported_on <= as_of]


# --- 2. Status classification helpers ---


def classify_outcome_report(
    delivery_id: str,
    event: str,
    report: Optional[OutcomeReport],
    decision_deadline: Optional[date] = None,
    restatement_count: int = 0,
) -> ResolvedOutcomeReport:
    """Classify a resolved (or missing) outcome report into confirmed/pending/unavailable/partial_window."""
    if report is None:
        return ResolvedOutcomeReport(
            delivery_id=delivery_id,
            event=event,
            status="unavailable",
            report=None,
            count=None,
            is_confirmed_zero=False,
            is_missing=True,
            settles_on=None,
            settles_before_deadline=None,
            restatement_count=restatement_count,
        )

    if report.count is None:
        return ResolvedOutcomeReport(
            delivery_id=delivery_id,
            event=event,
            status="pending",
            report=report,
            count=None,
            is_confirmed_zero=False,
            is_missing=False,
            settles_on=report.settles_on,
            settles_before_deadline=check_settles_before_deadline(
                report.settles_on, decision_deadline
            ),
            restatement_count=restatement_count,
        )

    if _is_partial_outcome_definition(report.measurement_definition):
        return ResolvedOutcomeReport(
            delivery_id=delivery_id,
            event=event,
            status="partial_window",
            report=report,
            count=report.count,
            is_confirmed_zero=False,
            is_missing=False,
            settles_on=report.settles_on,
            settles_before_deadline=None,
            restatement_count=restatement_count,
        )

    return ResolvedOutcomeReport(
        delivery_id=delivery_id,
        event=event,
        status="confirmed",
        report=report,
        count=report.count,
        is_confirmed_zero=(report.count == 0),
        is_missing=False,
        settles_on=None,
        settles_before_deadline=None,
        restatement_count=restatement_count,
    )


def classify_secondary_report(
    delivery_id: str,
    metric: str,
    report: Optional[SecondaryReport],
    as_of: date,
    decision_deadline: Optional[date] = None,
    delivery_date: Optional[date] = None,
    restatement_count: int = 0,
) -> ResolvedSecondaryReport:
    """Classify a resolved (or missing) secondary report while preserving 0 vs NULL vs missing."""
    if report is None:
        return ResolvedSecondaryReport(
            delivery_id=delivery_id,
            metric=metric,
            status="unavailable",
            report=None,
            numerator=None,
            denominator=None,
            is_confirmed_zero=False,
            is_missing=True,
            settles_on=None,
            settles_before_deadline=None,
            restatement_count=restatement_count,
        )

    if report.numerator is None:
        return ResolvedSecondaryReport(
            delivery_id=delivery_id,
            metric=metric,
            status="pending",
            report=report,
            numerator=None,
            denominator=report.denominator,
            is_confirmed_zero=False,
            is_missing=False,
            settles_on=report.settles_on,
            settles_before_deadline=check_settles_before_deadline(
                report.settles_on, decision_deadline
            ),
            restatement_count=restatement_count,
        )

    if report.denominator is None or report.denominator == 0:
        return ResolvedSecondaryReport(
            delivery_id=delivery_id,
            metric=metric,
            status="unavailable",
            report=report,
            numerator=report.numerator,
            denominator=report.denominator,
            is_confirmed_zero=False,
            is_missing=False,
            settles_on=None,
            settles_before_deadline=None,
            restatement_count=restatement_count,
        )

    if (
        delivery_date is not None
        and report.window_days > 0
        and (delivery_date + timedelta(days=report.window_days)) > as_of
    ):
        return ResolvedSecondaryReport(
            delivery_id=delivery_id,
            metric=metric,
            status="partial_window",
            report=report,
            numerator=report.numerator,
            denominator=report.denominator,
            is_confirmed_zero=False,
            is_missing=False,
            settles_on=None,
            settles_before_deadline=None,
            restatement_count=restatement_count,
        )

    return ResolvedSecondaryReport(
        delivery_id=delivery_id,
        metric=metric,
        status="confirmed",
        report=report,
        numerator=report.numerator,
        denominator=report.denominator,
        is_confirmed_zero=(report.numerator == 0),
        is_missing=False,
        settles_on=None,
        settles_before_deadline=None,
        restatement_count=restatement_count,
    )


# --- 3. Latest-snapshot resolution ---


def resolve_latest_outcome_reports(
    reports: Iterable[OutcomeReport],
    as_of: date,
    decision_deadline: Optional[date] = None,
) -> dict[tuple[str, str], ResolvedOutcomeReport]:
    """Filter by as_of, group by (delivery_id, event), and pick latest by (reported_on, report_id)."""
    visible = filter_outcome_reports_as_of(reports, as_of)
    grouped: dict[tuple[str, str], list[OutcomeReport]] = defaultdict(list)
    for rep in visible:
        grouped[(rep.delivery_id, rep.event)].append(rep)

    resolved: dict[tuple[str, str], ResolvedOutcomeReport] = {}
    for (delivery_id, event), group in grouped.items():
        group.sort(key=lambda r: (r.reported_on, _id_sort_key(r.report_id)))
        latest = group[-1]
        resolved[(delivery_id, event)] = classify_outcome_report(
            delivery_id=delivery_id,
            event=event,
            report=latest,
            decision_deadline=decision_deadline,
            restatement_count=len(group),
        )
    return resolved


def resolve_latest_secondary_reports(
    reports: Iterable[SecondaryReport],
    as_of: date,
    decision_deadline: Optional[date] = None,
    delivery_dates: Optional[dict[str, date]] = None,
) -> dict[tuple[str, str], ResolvedSecondaryReport]:
    """Filter by as_of, group by (delivery_id, metric), and pick latest by (reported_on, report_id)."""
    visible = filter_secondary_reports_as_of(reports, as_of)
    grouped: dict[tuple[str, str], list[SecondaryReport]] = defaultdict(list)
    for rep in visible:
        grouped[(rep.delivery_id, rep.metric)].append(rep)

    resolved: dict[tuple[str, str], ResolvedSecondaryReport] = {}
    for (delivery_id, metric), group in grouped.items():
        group.sort(key=lambda r: (r.reported_on, _id_sort_key(r.report_id)))
        latest = group[-1]
        ddate = delivery_dates.get(delivery_id) if delivery_dates else None
        resolved[(delivery_id, metric)] = classify_secondary_report(
            delivery_id=delivery_id,
            metric=metric,
            report=latest,
            as_of=as_of,
            decision_deadline=decision_deadline,
            delivery_date=ddate,
            restatement_count=len(group),
        )
    return resolved


def resolve_ad_limits(
    limits: Iterable[AdLimit],
    as_of: date,
) -> dict[tuple[str, str], ResolvedAdLimits]:
    """Filter ad_limits by reported_on <= as_of and separate active vs future-effective limits."""
    visible = filter_ad_limits_as_of(limits, as_of)
    grouped: dict[tuple[str, str], list[AdLimit]] = defaultdict(list)
    for lim in visible:
        grouped[(lim.scope_id, lim.ad_id)].append(lim)

    resolved: dict[tuple[str, str], ResolvedAdLimits] = {}
    for (scope_id, ad_id), group in grouped.items():
        history = sorted(
            group,
            key=lambda l: (l.reported_on, l.effective_on, _id_sort_key(l.limit_id)),
        )
        active_candidates = [l for l in history if l.effective_on <= as_of]
        active_candidates.sort(
            key=lambda l: (l.effective_on, l.reported_on, _id_sort_key(l.limit_id))
        )
        active_limit = active_candidates[-1] if active_candidates else None

        future_limits = tuple(
            sorted(
                (l for l in history if l.effective_on > as_of),
                key=lambda l: (l.effective_on, l.reported_on, _id_sort_key(l.limit_id)),
            )
        )
        resolved[(scope_id, ad_id)] = ResolvedAdLimits(
            scope_id=scope_id,
            ad_id=ad_id,
            active_limit=active_limit,
            advisory_future_limits=future_limits,
            visible_history=tuple(history),
        )
    return resolved


# --- 4. Case-level temporal snapshot builder ---


def build_temporal_case_snapshot(
    store: DataStore,
    case_id: str,
) -> TemporalCaseSnapshot:
    """Build a strictly cutoff-safe temporal view of all evidence for case_id."""
    request = store.get_request_by_case_id(case_id)
    if request is None:
        raise KeyError(f"Unknown case_id: {case_id!r}")

    as_of = request.as_of
    decision_deadline = request.decision_deadline

    scopes = store.get_scopes_by_case_id(case_id)
    deliveries = store.get_deliveries_by_case_id(case_id)
    delivery_dates = {d.delivery_id: d.delivery_date for d in deliveries}

    raw_outcomes: list[OutcomeReport] = []
    raw_secondaries: list[SecondaryReport] = []
    raw_ab_tests: list[ABTestRecord] = []
    raw_vsegs: list[VideoSegmentMetric] = []
    seen_ab_keys: set[tuple[str, str, str]] = set()

    for delivery in deliveries:
        raw_outcomes.extend(store.get_outcome_reports_by_delivery_id(delivery.delivery_id))
        raw_secondaries.extend(
            store.get_secondary_reports_by_delivery_id(delivery.delivery_id)
        )
        raw_vsegs.extend(store.get_video_segments_by_delivery_id(delivery.delivery_id))
        for ab in store.get_ab_tests_by_delivery_id(delivery.delivery_id):
            key = (ab.comparison_id, ab.arm_id, ab.delivery_id)
            if key not in seen_ab_keys:
                seen_ab_keys.add(key)
                raw_ab_tests.append(ab)

    # Also include peer arms of any comparison visible for this case's deliveries
    visible_case_ab = filter_ab_tests_as_of(raw_ab_tests, as_of)
    for comp_id in {ab.comparison_id for ab in visible_case_ab}:
        for arm_rec in store.get_ab_tests_by_comparison_id(comp_id):
            key = (arm_rec.comparison_id, arm_rec.arm_id, arm_rec.delivery_id)
            if key not in seen_ab_keys and arm_rec.reported_on <= as_of:
                seen_ab_keys.add(key)
                visible_case_ab.append(arm_rec)
    visible_case_ab.sort(
        key=lambda a: (a.reported_on, a.comparison_id, a.arm_id, a.delivery_id)
    )

    resolved_outcomes = resolve_latest_outcome_reports(
        raw_outcomes, as_of=as_of, decision_deadline=decision_deadline
    )
    resolved_secondaries = resolve_latest_secondary_reports(
        raw_secondaries,
        as_of=as_of,
        decision_deadline=decision_deadline,
        delivery_dates=delivery_dates,
    )

    # Materialize explicit missing-report markers for requested primary & secondary keys
    for delivery in deliveries:
        out_key = (delivery.delivery_id, request.success_event)
        if out_key not in resolved_outcomes:
            resolved_outcomes[out_key] = classify_outcome_report(
                delivery_id=delivery.delivery_id,
                event=request.success_event,
                report=None,
                decision_deadline=decision_deadline,
            )
        sec_key = (delivery.delivery_id, request.secondary_metric)
        if sec_key not in resolved_secondaries:
            resolved_secondaries[sec_key] = classify_secondary_report(
                delivery_id=delivery.delivery_id,
                metric=request.secondary_metric,
                report=None,
                as_of=as_of,
                decision_deadline=decision_deadline,
                delivery_date=delivery.delivery_date,
            )

    raw_limits: list[AdLimit] = []
    for scope in scopes:
        raw_limits.extend(store.get_ad_limits_by_scope_id(scope.scope_id))
    resolved_limits = resolve_ad_limits(raw_limits, as_of=as_of)

    visible_vsegs = filter_video_segments_as_of(raw_vsegs, as_of)
    vsegs_by_delivery: dict[str, list[VideoSegmentMetric]] = defaultdict(list)
    for seg in visible_vsegs:
        vsegs_by_delivery[seg.delivery_id].append(seg)
    sorted_vsegs = {
        did: tuple(sorted(segs, key=lambda s: (s.segment_start_ms, _id_sort_key(s.segment_report_id))))
        for did, segs in vsegs_by_delivery.items()
    }

    return TemporalCaseSnapshot(
        case_id=case_id,
        as_of=as_of,
        decision_deadline=decision_deadline,
        outcome_reports_by_key=resolved_outcomes,
        secondary_reports_by_key=resolved_secondaries,
        ad_limits_by_key=resolved_limits,
        ab_tests=tuple(visible_case_ab),
        video_segments_by_delivery_id=sorted_vsegs,
    )
