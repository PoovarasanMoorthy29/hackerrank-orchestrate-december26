"""Phase 2 tests for temporal filtering, restatements, status classification, and ad limits."""

from __future__ import annotations

from datetime import date
from pathlib import Path
import sys

import pytest

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from src.config import get_config
from src.data_store import DataStore
from src.models import (
    ABTestRecord,
    AdLimit,
    OutcomeReport,
    SecondaryReport,
    VideoSegmentMetric,
)
from src.temporal import (
    build_temporal_case_snapshot,
    check_settles_before_deadline,
    classify_outcome_report,
    classify_secondary_report,
    filter_ab_tests_as_of,
    filter_ad_limits_as_of,
    filter_outcome_reports_as_of,
    filter_secondary_reports_as_of,
    filter_video_segments_as_of,
    resolve_ad_limits,
    resolve_latest_outcome_reports,
    resolve_latest_secondary_reports,
)


@pytest.fixture(scope="module")
def store() -> DataStore:
    return DataStore.from_config(get_config(validate=True))


# --- 1. Future report exclusion across all 5 temporal tables ---


def test_future_report_exclusion_all_tables() -> None:
    as_of = date(2026, 6, 5)

    outcomes = [
        OutcomeReport(
            report_id="outcome-report_1",
            delivery_id="d1",
            event="ev",
            stage="outcome",
            count=10,
            reported_on=date(2026, 6, 5),
        ),
        OutcomeReport(
            report_id="outcome-report_2",
            delivery_id="d1",
            event="ev",
            stage="outcome",
            count=20,
            reported_on=date(2026, 6, 6),
        ),
    ]
    assert [r.report_id for r in filter_outcome_reports_as_of(outcomes, as_of)] == [
        "outcome-report_1"
    ]

    secs = [
        SecondaryReport(
            report_id="secondary-report_1",
            delivery_id="d1",
            metric="m",
            numerator=None,
            denominator=10,
            window_days=7,
            reported_on=date(2026, 6, 5),
            settles_on=date(2026, 6, 8),
        ),
        SecondaryReport(
            report_id="secondary-report_2",
            delivery_id="d1",
            metric="m",
            numerator=0,
            denominator=10,
            window_days=7,
            reported_on=date(2026, 6, 8),
        ),
    ]
    assert [r.report_id for r in filter_secondary_reports_as_of(secs, as_of)] == [
        "secondary-report_1"
    ]

    limits = [
        AdLimit(
            limit_id="ad-limit_1",
            scope_id="s1",
            ad_id="a1",
            max_spend_usd=50.0,
            effective_on=date(2026, 6, 5),
            reported_on=date(2026, 6, 5),
            reason="Current",
        ),
        AdLimit(
            limit_id="ad-limit_2",
            scope_id="s1",
            ad_id="a1",
            max_spend_usd=25.0,
            effective_on=date(2026, 6, 6),
            reported_on=date(2026, 6, 6),
            reason="Future",
        ),
    ]
    assert [l.limit_id for l in filter_ad_limits_as_of(limits, as_of)] == ["ad-limit_1"]

    ab_recs = [
        ABTestRecord(
            comparison_id="ab_1",
            arm_id="arm_01",
            delivery_id="d1",
            assignment_method="rand",
            changed_element="img",
            held_fixed="copy",
            reported_on=date(2026, 6, 5),
        ),
        ABTestRecord(
            comparison_id="ab_2",
            arm_id="arm_01",
            delivery_id="d2",
            assignment_method="rand",
            changed_element="img",
            held_fixed="copy",
            reported_on=date(2026, 6, 6),
        ),
    ]
    assert [a.comparison_id for a in filter_ab_tests_as_of(ab_recs, as_of)] == ["ab_1"]

    vsegs = [
        VideoSegmentMetric(
            segment_report_id="vs_1",
            delivery_id="d1",
            segment_start_ms=0,
            segment_end_ms=3000,
            playbacks_at_start=100,
            playbacks_at_end=60,
            cta_clicks=5,
            reported_on=date(2026, 6, 5),
        ),
        VideoSegmentMetric(
            segment_report_id="vs_2",
            delivery_id="d1",
            segment_start_ms=3000,
            segment_end_ms=6000,
            playbacks_at_start=60,
            playbacks_at_end=40,
            cta_clicks=10,
            reported_on=date(2026, 6, 6),
        ),
    ]
    assert [v.segment_report_id for v in filter_video_segments_as_of(vsegs, as_of)] == [
        "vs_1"
    ]


# --- 2. Latest restatement selection & identical date tie-breaking ---


def test_latest_restatement_and_tie_breaker_identical_dates() -> None:
    as_of = date(2026, 9, 26)
    reports = [
        OutcomeReport(
            report_id="outcome-report_10",
            delivery_id="d1",
            event="ev",
            stage="outcome",
            count=83,
            reported_on=date(2026, 9, 25),
            measurement_definition="Signed return reconciliation.",
        ),
        OutcomeReport(
            report_id="outcome-report_9",
            delivery_id="d1",
            event="ev",
            stage="outcome",
            count=90,
            reported_on=date(2026, 9, 25),
        ),
        OutcomeReport(
            report_id="outcome-report_2",
            delivery_id="d1",
            event="ev",
            stage="outcome",
            count=95,
            reported_on=date(2026, 9, 14),
        ),
        OutcomeReport(
            report_id="outcome-report_99",
            delivery_id="d1",
            event="ev",
            stage="outcome",
            count=70,
            reported_on=date(2026, 9, 27),  # Future: must be ignored
        ),
    ]
    resolved = resolve_latest_outcome_reports(reports, as_of=as_of)
    res = resolved[("d1", "ev")]
    assert res.status == "confirmed"
    assert res.count == 83
    assert res.report is not None
    assert res.report.report_id == "outcome-report_10"
    assert res.restatement_count == 3


def test_secondary_tie_breaker_identical_dates() -> None:
    as_of = date(2026, 6, 10)
    reports = [
        SecondaryReport(
            report_id="secondary-report_12",
            delivery_id="d1",
            metric="m",
            numerator=2,
            denominator=20,
            window_days=7,
            reported_on=date(2026, 6, 9),
        ),
        SecondaryReport(
            report_id="secondary-report_9",
            delivery_id="d1",
            metric="m",
            numerator=None,
            denominator=20,
            window_days=7,
            reported_on=date(2026, 6, 9),
            settles_on=date(2026, 6, 12),
        ),
    ]
    resolved = resolve_latest_secondary_reports(reports, as_of=as_of)
    res = resolved[("d1", "m")]
    assert res.status == "confirmed"
    assert res.numerator == 2
    assert res.report is not None and res.report.report_id == "secondary-report_12"


# --- 3. Pending vs confirmed zero vs missing vs partial_window ---


def test_pending_vs_confirmed_zero_vs_missing_outcomes() -> None:
    zero_rep = OutcomeReport(
        report_id="o1",
        delivery_id="d1",
        event="ev",
        stage="outcome",
        count=0,
        reported_on=date(2026, 5, 1),
    )
    res_zero = classify_outcome_report("d1", "ev", zero_rep)
    assert res_zero.status == "confirmed"
    assert res_zero.count == 0
    assert res_zero.is_confirmed_zero is True
    assert res_zero.is_missing is False

    pending_rep = OutcomeReport(
        report_id="o2",
        delivery_id="d2",
        event="ev",
        stage="outcome",
        count=None,
        reported_on=date(2026, 5, 1),
        settles_on=date(2026, 5, 5),
    )
    res_pending = classify_outcome_report(
        "d2", "ev", pending_rep, decision_deadline=date(2026, 5, 4)
    )
    assert res_pending.status == "pending"
    assert res_pending.count is None
    assert res_pending.is_confirmed_zero is False
    assert res_pending.is_missing is False
    assert res_pending.settles_before_deadline is False

    res_missing = classify_outcome_report("d3", "ev", None)
    assert res_missing.status == "unavailable"
    assert res_missing.count is None
    assert res_missing.is_confirmed_zero is False
    assert res_missing.is_missing is True


def test_missing_and_zero_denominator_and_partial_secondary_reports() -> None:
    as_of = date(2026, 5, 10)

    missing = classify_secondary_report("d1", "ret_rate", None, as_of=as_of)
    assert missing.status == "unavailable"
    assert missing.is_missing is True
    assert missing.is_confirmed_zero is False

    zero_num = SecondaryReport(
        report_id="sr1",
        delivery_id="d2",
        metric="ret_rate",
        numerator=0,
        denominator=30,
        window_days=7,
        reported_on=date(2026, 5, 10),
    )
    res_zero = classify_secondary_report(
        "d2", "ret_rate", zero_num, as_of=as_of, delivery_date=date(2026, 5, 1)
    )
    assert res_zero.status == "confirmed"
    assert res_zero.numerator == 0
    assert res_zero.is_confirmed_zero is True

    zero_den = SecondaryReport(
        report_id="sr2",
        delivery_id="d3",
        metric="ret_rate",
        numerator=0,
        denominator=0,
        window_days=7,
        reported_on=date(2026, 5, 10),
    )
    res_zero_den = classify_secondary_report("d3", "ret_rate", zero_den, as_of=as_of)
    assert res_zero_den.status == "unavailable"
    assert res_zero_den.is_missing is False

    early_win = SecondaryReport(
        report_id="sr3",
        delivery_id="d4",
        metric="ret_rate",
        numerator=1,
        denominator=10,
        window_days=7,
        reported_on=date(2026, 5, 10),
    )
    res_partial = classify_secondary_report(
        "d4", "ret_rate", early_win, as_of=as_of, delivery_date=date(2026, 5, 6)
    )
    assert res_partial.status == "partial_window"


def test_outcome_partial_window_vs_signed_review_wording() -> None:
    partial_rep = OutcomeReport(
        report_id="o_part",
        delivery_id="d1",
        event="landing_engaged_session",
        stage="funnel",
        count=322,
        reported_on=date(2026, 11, 19),
        measurement_definition="Engaged sessions. The final day is a partial export.",
    )
    assert classify_outcome_report("d1", "landing_engaged_session", partial_rep).status == "partial_window"

    signed_rep = OutcomeReport(
        report_id="o_signed",
        delivery_id="d2",
        event="four_distinct_lines_active_and_ports_complete",
        stage="outcome",
        count=48,
        reported_on=date(2026, 2, 23),
        measurement_definition=(
            "Signed review replacing the cumulative snapshot. "
            "Exclusions include duplicate line event, incomplete port, or fewer than four distinct active lines."
        ),
    )
    assert classify_outcome_report(
        "d2", "four_distinct_lines_active_and_ports_complete", signed_rep
    ).status == "confirmed"


# --- 4. Future-effective ad limits & tie breaking ---


def test_ad_limits_active_vs_future_effective_advisory() -> None:
    as_of = date(2026, 1, 27)
    limits = [
        AdLimit(
            limit_id="ad-limit_09",
            scope_id="scope_287",
            ad_id="ad_01",
            max_spend_usd=91.0,
            effective_on=date(2026, 1, 22),
            reported_on=date(2026, 1, 22),
            reason="Provisional",
        ),
        AdLimit(
            limit_id="ad-limit_10",
            scope_id="scope_287",
            ad_id="ad_01",
            max_spend_usd=47.0,
            effective_on=date(2026, 1, 26),
            reported_on=date(2026, 1, 26),
            reason="Signed",
        ),
        AdLimit(
            limit_id="ad-limit_adv",
            scope_id="scope_287",
            ad_id="ad_01",
            max_spend_usd=35.0,
            effective_on=date(2026, 1, 29),
            reported_on=date(2026, 1, 27),
            reason="Scheduled reduction visible today, effective later",
        ),
        AdLimit(
            limit_id="ad-limit_future_rep",
            scope_id="scope_287",
            ad_id="ad_01",
            max_spend_usd=10.0,
            effective_on=date(2026, 1, 28),
            reported_on=date(2026, 1, 28),
            reason="Reported after as_of",
        ),
    ]
    resolved = resolve_ad_limits(limits, as_of=as_of)[("scope_287", "ad_01")]
    assert resolved.active_limit is not None
    assert resolved.active_limit.limit_id == "ad-limit_10"
    assert resolved.active_limit.max_spend_usd == 47.0
    assert [l.limit_id for l in resolved.advisory_future_limits] == ["ad-limit_adv"]
    assert len(resolved.visible_history) == 3


def test_ad_limits_identical_dates_tie_breaker() -> None:
    as_of = date(2026, 5, 10)
    limits = [
        AdLimit(
            limit_id="ad-limit_9",
            scope_id="s1",
            ad_id="a1",
            max_spend_usd=80.0,
            effective_on=date(2026, 5, 10),
            reported_on=date(2026, 5, 10),
            reason="Earlier ID",
        ),
        AdLimit(
            limit_id="ad-limit_10",
            scope_id="s1",
            ad_id="a1",
            max_spend_usd=60.0,
            effective_on=date(2026, 5, 10),
            reported_on=date(2026, 5, 10),
            reason="Later ID",
        ),
    ]
    resolved = resolve_ad_limits(limits, as_of=as_of)[("s1", "a1")]
    assert resolved.active_limit is not None
    assert resolved.active_limit.limit_id == "ad-limit_10"


# --- 5. Deadline settlement checks ---


def test_settles_before_deadline_helper() -> None:
    assert check_settles_before_deadline(date(2026, 1, 20), date(2026, 1, 22)) is True
    assert check_settles_before_deadline(date(2026, 1, 22), date(2026, 1, 22)) is True
    assert check_settles_before_deadline(date(2026, 1, 23), date(2026, 1, 22)) is False
    assert check_settles_before_deadline(None, date(2026, 1, 22)) is None


# --- 6. Real dataset integration tests across sample & scored cases ---


def test_dataset_case_01_temporal_snapshot(store: DataStore) -> None:
    snap = build_temporal_case_snapshot(store, "case_01")
    sec_d4 = snap.secondary_reports_by_key[("delivery_04", "seven_day_uninstall_rate")]
    assert sec_d4.status == "pending"
    assert sec_d4.numerator is None
    assert sec_d4.denominator == 28
    assert sec_d4.settles_on == date(2026, 6, 8)
    assert sec_d4.settles_before_deadline is False
    assert sec_d4.report is not None and sec_d4.report.report_id == "secondary-report_04"

    lim = snap.ad_limits_by_key[("scope_110", "ad_12")]
    assert lim.active_limit is not None
    assert lim.active_limit.limit_id == "ad-limit_01"
    assert lim.active_limit.max_spend_usd == 55.0
    assert {ab.comparison_id for ab in snap.ab_tests} == {"ab-test_01"}


def test_dataset_case_13_pending_before_and_after_deadline(store: DataStore) -> None:
    snap = build_temporal_case_snapshot(store, "case_13")
    # deadline = 2026-01-22
    ne_ad56 = snap.secondary_reports_by_key[("delivery_203", "qualified_demo_no_show_rate")]
    assert ne_ad56.status == "pending"
    assert ne_ad56.settles_on == date(2026, 1, 20)
    assert ne_ad56.settles_before_deadline is True

    wc_ad54 = snap.secondary_reports_by_key[("delivery_209", "qualified_demo_no_show_rate")]
    assert wc_ad54.status == "pending"
    assert wc_ad54.settles_on == date(2026, 1, 23)
    assert wc_ad54.settles_before_deadline is False


def test_dataset_case_24_confirmed_zero_vs_pending(store: DataStore) -> None:
    snap = build_temporal_case_snapshot(store, "case_24")
    zero_sec = snap.secondary_reports_by_key[("delivery_390", "test_checkout_misrouting_rate")]
    assert zero_sec.status == "confirmed"
    assert zero_sec.numerator == 0
    assert zero_sec.denominator == 30
    assert zero_sec.is_confirmed_zero is True

    pend_sec = snap.secondary_reports_by_key[("delivery_391", "test_checkout_misrouting_rate")]
    assert pend_sec.status == "pending"
    assert pend_sec.numerator is None
    assert pend_sec.is_confirmed_zero is False


def test_dataset_restatements_and_future_cutoff_cases(store: DataStore) -> None:
    # case_161: outcome-report_5217 (83) replaces outcome-report_1354 (90) before as_of=2026-09-26
    snap_161 = build_temporal_case_snapshot(store, "case_161")
    out_161 = snap_161.outcome_reports_by_key[
        ("delivery_649", "retained_eligible_air_monarch_iv_order")
    ]
    assert out_161.status == "confirmed"
    assert out_161.count == 83
    assert out_161.restatement_count == 2

    # case_59: as_of=2026-07-24 excludes outcome-report_1669 (2026-07-25)
    snap_59 = build_temporal_case_snapshot(store, "case_59")
    out_59 = snap_59.outcome_reports_by_key[
        ("delivery_831", "fulfilled_paid_featured_tiramisu_drink_order")
    ]
    assert out_59.status == "confirmed"
    assert out_59.count == 220
    assert out_59.report is not None and out_59.report.report_id == "outcome-report_1666"

    # case_50: ad-limit_10 active ($47), ad-limit_11 (2026-01-28) excluded at as_of=2026-01-27
    snap_50 = build_temporal_case_snapshot(store, "case_50")
    lim_50 = snap_50.ad_limits_by_key[("scope_287", "ad_01")]
    assert lim_50.active_limit is not None
    assert lim_50.active_limit.limit_id == "ad-limit_10"
    assert lim_50.active_limit.max_spend_usd == 47.0
    assert len(lim_50.visible_history) == 2

    # Missing secondary reports on client deliveries (e.g., delivery_717 in its case)
    deliv_717 = store.get_delivery("delivery_717")
    assert deliv_717 is not None
    scope_717 = store.get_scope(deliv_717.scope_id)
    assert scope_717 is not None and scope_717.case_id is not None
    req_717 = store.get_request_by_case_id(scope_717.case_id)
    assert req_717 is not None
    snap_717 = build_temporal_case_snapshot(store, scope_717.case_id)
    sec_717 = snap_717.secondary_reports_by_key[("delivery_717", req_717.secondary_metric)]
    assert sec_717.status == "unavailable"
    assert sec_717.is_missing is True


def test_no_future_reported_records_across_all_537_cases(store: DataStore) -> None:
    for req in store.get_all_requests():
        snap = build_temporal_case_snapshot(store, req.case_id)
        for out in snap.outcome_reports_by_key.values():
            if out.report is not None:
                assert out.report.reported_on <= req.as_of
        for sec in snap.secondary_reports_by_key.values():
            if sec.report is not None:
                assert sec.report.reported_on <= req.as_of
        for lim_bundle in snap.ad_limits_by_key.values():
            for lim in lim_bundle.visible_history:
                assert lim.reported_on <= req.as_of
            if lim_bundle.active_limit is not None:
                assert lim_bundle.active_limit.effective_on <= req.as_of
            for fut in lim_bundle.advisory_future_limits:
                assert fut.effective_on > req.as_of
        for ab in snap.ab_tests:
            assert ab.reported_on <= req.as_of
        for segs in snap.video_segments_by_delivery_id.values():
            for seg in segs:
                assert seg.reported_on <= req.as_of
