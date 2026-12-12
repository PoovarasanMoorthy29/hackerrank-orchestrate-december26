"""Phase 3 tests for deterministic metrics calculation, pooling, and sample_output verification."""

from __future__ import annotations

import csv
import json
from datetime import date
from pathlib import Path
import sys

import pytest

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from src.config import get_config
from src.data_store import DataStore
from src.metrics_engine import (
    compute_case_metrics,
    compute_delivery_metrics,
    compute_primary_metric,
    compute_secondary_metric,
)
from src.models import DeliveryRecord, MarketingRequest, OutcomeReport, SecondaryReport
from src.temporal import (
    build_temporal_case_snapshot,
    classify_outcome_report,
    classify_secondary_report,
)


@pytest.fixture(scope="module")
def store() -> DataStore:
    return DataStore.from_config(get_config(validate=True))


# --- 1. Primary objective unit tests ---


def test_primary_objectives_cpo_max_and_net_value_with_incentives() -> None:
    cpo = compute_primary_metric(
        objective="cost_per_outcome",
        spend_usd=73.0,
        qualifying_outcomes=8,
        outcome_status="confirmed",
    )
    assert cpo.value == 9.12
    assert cpo.unit == "USD"
    assert cpo.status == "confirmed"

    # Zero outcomes under CPO cannot divide by zero -> unavailable
    cpo_zero = compute_primary_metric(
        objective="cost_per_outcome",
        spend_usd=50.0,
        qualifying_outcomes=0,
        outcome_status="confirmed",
    )
    assert cpo_zero.value is None
    assert cpo_zero.status == "unavailable"

    max_out = compute_primary_metric(
        objective="max_confirmed_outcomes",
        spend_usd=64.0,
        qualifying_outcomes=17,
        outcome_status="confirmed",
    )
    assert max_out.value == 17
    assert max_out.unit == "count"

    net_basic = compute_primary_metric(
        objective="net_value",
        spend_usd=52.0,
        qualifying_outcomes=16,
        outcome_status="confirmed",
        outcome_value_usd=42.0,
    )
    assert net_basic.value == 620.0
    assert net_basic.unit == "USD"

    net_incentive = compute_primary_metric(
        objective="net_value",
        spend_usd=100.0,
        qualifying_outcomes=20,
        outcome_status="confirmed",
        outcome_value_usd=15.0,
        incentive_cost_usd=2.5,
    )
    # 20 * (15.0 - 2.5) - 100.0 = 150.0
    assert net_incentive.value == 150.0


# --- 2. Confirmed zero vs pending vs missing vs partial_window ---


def test_confirmed_zero_vs_pending_vs_missing_and_partial() -> None:
    as_of = date(2026, 10, 8)
    req = MarketingRequest(
        case_id="c_test",
        campaign_id="campaign_01",
        question="Q",
        as_of=as_of,
        decision_deadline=date(2026, 10, 11),
        budget_usd=100.0,
        objective="max_confirmed_outcomes",
        success_event="ev",
        secondary_metric="sec_m",
        secondary_operator="<=",
        secondary_limit_pct=4.0,
    )
    d = DeliveryRecord(
        delivery_id="d1",
        scope_id="s1",
        delivery_date=date(2026, 9, 26),
        impressions=1000,
        clicks=50,
        spend_usd=50.0,
        ad_id="a1",
    )

    out_zero = classify_outcome_report(
        "d1",
        "ev",
        OutcomeReport(
            report_id="o1",
            delivery_id="d1",
            event="ev",
            stage="outcome",
            count=0,
            reported_on=as_of,
        ),
    )
    sec_zero = classify_secondary_report(
        "d1",
        "sec_m",
        SecondaryReport(
            report_id="sr1",
            delivery_id="d1",
            metric="sec_m",
            numerator=0,
            denominator=30,
            window_days=7,
            reported_on=as_of,
        ),
        as_of=as_of,
    )
    dm_zero = compute_delivery_metrics(d, req, out_zero, sec_zero)
    assert dm_zero.primary.status == "confirmed"
    assert dm_zero.primary.value == 0
    assert dm_zero.secondary.status == "confirmed"
    assert dm_zero.secondary.value == 0.0
    assert dm_zero.secondary.meets_limit is True

    out_pend = classify_outcome_report(
        "d1",
        "ev",
        OutcomeReport(
            report_id="o2",
            delivery_id="d1",
            event="ev",
            stage="outcome",
            count=None,
            reported_on=as_of,
            settles_on=date(2026, 10, 12),
        ),
    )
    sec_pend = classify_secondary_report(
        "d1",
        "sec_m",
        SecondaryReport(
            report_id="sr2",
            delivery_id="d1",
            metric="sec_m",
            numerator=None,
            denominator=30,
            window_days=7,
            reported_on=as_of,
            settles_on=date(2026, 10, 12),
        ),
        as_of=as_of,
    )
    dm_pend = compute_delivery_metrics(d, req, out_pend, sec_pend)
    assert dm_pend.primary.status == "pending"
    assert dm_pend.primary.value is None
    assert dm_pend.secondary.status == "pending"
    assert dm_pend.secondary.value is None
    assert dm_pend.secondary.meets_limit is None

    sec_missing = classify_secondary_report("d1", "sec_m", None, as_of=as_of)
    dm_missing = compute_delivery_metrics(d, req, out_zero, sec_missing)
    assert dm_missing.secondary.status == "unavailable"
    assert dm_missing.secondary.value is None
    assert dm_missing.secondary.meets_limit is None

    out_part = classify_outcome_report(
        "d1",
        "ev",
        OutcomeReport(
            report_id="o3",
            delivery_id="d1",
            event="ev",
            stage="outcome",
            count=12,
            reported_on=as_of,
            measurement_definition="Engaged sessions. The final day is a partial export.",
        ),
    )
    sec_part = classify_secondary_report(
        "d1",
        "sec_m",
        SecondaryReport(
            report_id="sr3",
            delivery_id="d1",
            metric="sec_m",
            numerator=1,
            denominator=25,
            window_days=7,
            reported_on=as_of,
        ),
        as_of=as_of,
        delivery_date=date(2026, 10, 5),
    )
    dm_part = compute_delivery_metrics(d, req, out_part, sec_part)
    assert dm_part.primary.status == "partial_window"
    assert dm_part.primary.value == 12
    assert dm_part.secondary.status == "partial_window"
    assert dm_part.secondary.value == 4.0
    assert dm_part.secondary.meets_limit is None


# --- 3. Secondary <= and >= constraints & equality boundary ---


def test_secondary_operators_and_equality_boundaries() -> None:
    as_of = date(2026, 2, 15)
    sec_94 = classify_secondary_report(
        "d1",
        "m",
        SecondaryReport(
            report_id="sr1",
            delivery_id="d1",
            metric="m",
            numerator=47,
            denominator=50,
            window_days=7,
            reported_on=as_of,
        ),
        as_of=as_of,
    )
    res_ge_eq = compute_secondary_metric("m", ">=", 94.0, sec_94)
    assert res_ge_eq.value == 94.0
    assert res_ge_eq.meets_limit is True

    res_ge_fail = compute_secondary_metric("m", ">=", 94.1, sec_94)
    assert res_ge_fail.meets_limit is False

    sec_10 = classify_secondary_report(
        "d2",
        "m",
        SecondaryReport(
            report_id="sr2",
            delivery_id="d2",
            metric="m",
            numerator=1,
            denominator=10,
            window_days=7,
            reported_on=as_of,
        ),
        as_of=as_of,
    )
    res_le_eq = compute_secondary_metric("m", "<=", 10.0, sec_10)
    assert res_le_eq.value == 10.0
    assert res_le_eq.meets_limit is True

    res_le_fail = compute_secondary_metric("m", "<=", 9.99, sec_10)
    assert res_le_fail.meets_limit is False


# --- 4. Multiple-delivery pooling & A/B arm pooling on real dataset ---


def test_multi_delivery_scope_ad_and_ab_arm_pooling(store: DataStore) -> None:
    # scope_135 + ad_146 has two deliveries (delivery_536 & delivery_537), which also form arm_02 of ab-test_412
    d536 = store.get_delivery("delivery_536")
    assert d536 is not None
    scope_135 = store.get_scope("scope_135")
    assert scope_135 is not None and scope_135.case_id is not None

    bundle = compute_case_metrics(store, scope_135.case_id)
    pooled = bundle.get_scope_ad("scope_135", "ad_146")
    assert pooled is not None
    assert pooled.delivery_ids == ("delivery_536", "delivery_537")
    assert pooled.spend_usd == round(528.08 + 352.08, 2)
    assert pooled.qualifying_outcomes == 48 + 144
    assert pooled.primary.value == round(880.16 / 192, 2)
    assert pooled.secondary.numerator == 32 + 32
    assert pooled.secondary.denominator == 400 + 320
    assert pooled.secondary.value == round(100.0 * 64 / 720, 2)

    ab_412 = next(
        c for c in bundle.ab_comparisons if c.comparison_id == "ab-test_412"
    )
    arm_01 = next(a for a in ab_412.arms if a.arm_id == "arm_01")
    arm_02 = next(a for a in ab_412.arms if a.arm_id == "arm_02")
    assert arm_01.delivery_ids == ("delivery_535",)
    assert arm_02.delivery_ids == ("delivery_536", "delivery_537")
    assert arm_02.spend_usd == pooled.spend_usd
    assert arm_02.qualifying_outcomes == pooled.qualifying_outcomes
    assert arm_02.primary.value == pooled.primary.value
    assert arm_02.secondary.value == pooled.secondary.value


def test_case_01_and_case_32_ab_test_arm_metrics(store: DataStore) -> None:
    b01 = compute_case_metrics(store, "case_01")
    assert len(b01.ab_comparisons) == 1
    ab01 = b01.ab_comparisons[0]
    assert ab01.comparison_id == "ab-test_01"
    arm_a = next(a for a in ab01.arms if a.arm_id == "arm_01")
    arm_b = next(a for a in ab01.arms if a.arm_id == "arm_02")
    assert arm_a.primary.value == 6.0 and arm_a.secondary.value == 12.0 and arm_a.secondary.meets_limit is False
    assert arm_b.primary.value == 9.0 and arm_b.secondary.value == 4.0 and arm_b.secondary.meets_limit is True

    b32 = compute_case_metrics(store, "case_32")
    assert len(b32.ab_comparisons) == 1
    ab32 = b32.ab_comparisons[0]
    assert ab32.comparison_id == "ab-test_32"
    assert [a.primary.value for a in ab32.arms] == [2.0, 3.0]
    assert [a.secondary.value for a in ab32.arms] == [2.0, 3.0]


def test_never_uses_future_reports_even_with_custom_snapshot(store: DataStore) -> None:
    # case_59 has outcome-report_1669 on 2026-07-25 (> as_of 2026-07-24)
    snap = build_temporal_case_snapshot(store, "case_59")
    bundle = compute_case_metrics(store, "case_59", snapshot=snap, per_ad_outcome_values={"ad_101": 10.0, "ad_102": 10.0, "ad_103": 10.0, "ad_104": 10.0, "ad_106": 10.0})
    dm = bundle.get_scope_ad("scope_226", "ad_102")
    # Ensure delivery_831 uses count=220 (reported 2026-07-16), not 120 (reported 2026-07-25)
    found = [m for m in bundle.scope_ad_metrics if "delivery_831" in m.delivery_ids]
    assert len(found) == 1
    assert found[0].qualifying_outcomes == 220


# --- 5. Full regression check against all 37 sample_output.csv entries ---


def test_all_37_sample_output_decision_metrics_match_exactly(store: DataStore) -> None:
    cfg = get_config(validate=True)
    with cfg.sample_output_csv.open("r", encoding="utf-8", newline="") as handle:
        sample_rows = list(csv.DictReader(handle))

    assert len(sample_rows) == 37
    checked_entries = 0

    for row in sample_rows:
        case_id = row["case_id"]
        expected_list = json.loads(row["decision_metrics_json"])
        bundle = compute_case_metrics(store, case_id)

        for exp in expected_list:
            scope_id = exp["scope"]["scope_id"]
            ad_id = exp["ad_variant_id"]
            calc = bundle.get_scope_ad(scope_id, ad_id)
            assert calc is not None, f"Missing calculated metrics for {case_id} ({scope_id}, {ad_id})"

            if "spend_usd" in exp:
                assert calc.spend_usd == exp["spend_usd"], (case_id, scope_id, ad_id)
            if "qualifying_outcomes" in exp:
                assert calc.qualifying_outcomes == exp["qualifying_outcomes"], (case_id, scope_id, ad_id)

            exp_p = exp["primary"]
            assert calc.primary.name == exp_p["name"], (case_id, scope_id, ad_id)
            assert calc.primary.unit == exp_p["unit"], (case_id, scope_id, ad_id)
            assert calc.primary.status == exp_p["status"], (case_id, scope_id, ad_id)
            assert calc.primary.value == exp_p["value"], (case_id, scope_id, ad_id)

            exp_s = exp["secondary"]
            assert calc.secondary.name == exp_s["name"], (case_id, scope_id, ad_id)
            assert calc.secondary.unit == exp_s["unit"], (case_id, scope_id, ad_id)
            assert calc.secondary.status == exp_s["status"], (case_id, scope_id, ad_id)
            assert calc.secondary.operator == exp_s["operator"], (case_id, scope_id, ad_id)
            assert calc.secondary.limit == exp_s["limit"], (case_id, scope_id, ad_id)
            assert calc.secondary.meets_limit == exp_s["meets_limit"], (case_id, scope_id, ad_id)
            assert calc.secondary.value == exp_s["value"], (case_id, scope_id, ad_id)
            if "numerator" in exp_s:
                assert calc.secondary.numerator == exp_s["numerator"]
            if "denominator" in exp_s:
                assert calc.secondary.denominator == exp_s["denominator"]

            checked_entries += 1

    assert checked_entries == 270
