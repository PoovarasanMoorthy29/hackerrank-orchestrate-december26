"""Phase 4 tests for deterministic budget allocation, reservations, and test feasibility."""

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

from src.allocator import (
    AllocationOptions,
    TestSpec,
    _compute_effective_caps,
    _standard_rank_key,
    allocate_case,
    evaluate_test_feasibility,
)
from src.config import get_config
from src.data_store import DataStore
from src.metrics_engine import (
    PrimaryMetricResult,
    ScopeAdMetrics,
    SecondaryMetricResult,
)
from src.models import AdLimit, CaseScope


@pytest.fixture(scope="module")
def store() -> DataStore:
    return DataStore.from_config(get_config(validate=True))


# --- 1. Caps, NULL scope limits, and remaining_capacity ---


def test_effective_caps_null_scope_and_remaining_capacity() -> None:
    as_of = date(2026, 6, 5)
    scope_null = CaseScope(
        scope_id="s_null",
        case_id="c1",
        country="US",
        audience="aud",
        platform="Facebook",
        channel="facebook_feed",
        eligible=True,
        max_spend_usd=None,
    )
    sc_cap, ad_cap, eff_cap, rem_cap = _compute_effective_caps(
        scope_null, request_budget_usd=150.0, limit_bundle=None
    )
    assert sc_cap == 150.0
    assert ad_cap is None
    assert eff_cap == 150.0
    assert rem_cap is None

    # remaining_capacity == 0 forces effective cap to 0 even if max_spend_usd is None
    from src.temporal import ResolvedAdLimits

    lim_zero_cap = ResolvedAdLimits(
        scope_id="s_null",
        ad_id="a1",
        active_limit=AdLimit(
            limit_id="l1",
            scope_id="s_null",
            ad_id="a1",
            max_spend_usd=50.0,
            remaining_capacity=0,
            effective_on=as_of,
            reported_on=as_of,
            reason="Out of stock",
        ),
    )
    _, ad_cap2, eff_cap2, rem_cap2 = _compute_effective_caps(
        scope_null, request_budget_usd=150.0, limit_bundle=lim_zero_cap
    )
    assert ad_cap2 == 0.0
    assert eff_cap2 == 0.0
    assert rem_cap2 == 0


# --- 2. Multiple ads sharing one scope ---


def test_multiple_ads_sharing_one_scope_real_cases(store: DataStore) -> None:
    plan_16 = allocate_case(store, "case_16")
    assert plan_16.to_allocations_json_dicts() == [
        {"ad_variant_id": "ad_69", "scope": {"scope_id": "scope_93"}, "allocation_usd": 30},
        {"ad_variant_id": "ad_70", "scope": {"scope_id": "scope_121"}, "allocation_usd": 89},
        {"ad_variant_id": "ad_70", "scope": {"scope_id": "scope_93"}, "allocation_usd": 45},
    ]
    assert plan_16.unallocated_budget_output == 36

    plan_26 = allocate_case(store, "case_26")
    assert plan_26.to_allocations_json_dicts() == [
        {"ad_variant_id": "ad_120", "scope": {"scope_id": "scope_70"}, "allocation_usd": 25},
        {"ad_variant_id": "ad_120", "scope": {"scope_id": "scope_113"}, "allocation_usd": 87},
        {"ad_variant_id": "ad_117", "scope": {"scope_id": "scope_70"}, "allocation_usd": 50},
    ]
    assert plan_26.unallocated_budget_output == 0


# --- 3. Secondary rejection & creative restriction ---


def test_secondary_rejection_and_creative_restriction_override(store: DataStore) -> None:
    # case_13 has all settled NE options failing secondary limit and others pending -> 0 allocated
    plan_13 = allocate_case(store, "case_13")
    assert plan_13.allocations == ()
    assert plan_13.unallocated_budget_output == 200
    assert all(not c.eligible for c in plan_13.candidates)

    # Creative block override excludes winning ad_12 in scope_110 of case_01
    plan_01_blocked = allocate_case(
        store,
        "case_01",
        options=AllocationOptions(blocked_scope_ads={("scope_110", "ad_12")}),
    )
    assert plan_01_blocked.to_allocations_json_dicts() == [
        {"ad_variant_id": "ad_13", "scope": {"scope_id": "scope_29"}, "allocation_usd": 110}
    ]
    assert plan_01_blocked.unallocated_budget_output == 70
    blocked_cand = next(
        c
        for c in plan_01_blocked.candidates
        if c.scope_id == "scope_110" and c.ad_id == "ad_12"
    )
    assert "creative_or_campaign_restriction" in blocked_cand.rejection_reasons


# --- 4. Objective ranking & deterministic tie-breaking ---


def test_objective_ranking_and_tie_breaking() -> None:
    m_high_out = ScopeAdMetrics(
        scope_id="s1",
        ad_id="a1",
        delivery_ids=("d1",),
        spend_usd=60.0,
        qualifying_outcomes=20,
        primary=PrimaryMetricResult(
            name="cost_per_outcome", value=3.0, unit="USD", status="confirmed"
        ),
        secondary=SecondaryMetricResult(
            name="sec", value=2.0, status="confirmed", operator="<=", limit=5.0, meets_limit=True
        ),
        deliveries=(),
    )
    m_low_out = ScopeAdMetrics(
        scope_id="s2",
        ad_id="a2",
        delivery_ids=("d2",),
        spend_usd=30.0,
        qualifying_outcomes=10,
        primary=PrimaryMetricResult(
            name="cost_per_outcome", value=3.0, unit="USD", status="confirmed"
        ),
        secondary=SecondaryMetricResult(
            name="sec", value=2.0, status="confirmed", operator="<=", limit=5.0, meets_limit=True
        ),
        deliveries=(),
    )
    # Same CPO ($3.00): higher qualifying outcomes (20 > 10) ranks earlier
    assert _standard_rank_key(m_high_out, "cost_per_outcome", False) < _standard_rank_key(
        m_low_out, "cost_per_outcome", False
    )


def test_net_value_per_dollar_vs_total_net_value(store: DataStore) -> None:
    # case_12 explicitly asks for net contribution per dollar of spend -> scope_101 ($75) before scope_46 ($50)
    plan_12 = allocate_case(store, "case_12")
    assert plan_12.to_allocations_json_dicts() == [
        {"ad_variant_id": "ad_53", "scope": {"scope_id": "scope_101"}, "allocation_usd": 75},
        {"ad_variant_id": "ad_53", "scope": {"scope_id": "scope_46"}, "allocation_usd": 50},
    ]

    # case_27 ranks by net_value -> scope_26 ($620) gets $84, scope_07 ($536) gets $86
    plan_27 = allocate_case(store, "case_27")
    assert plan_27.to_allocations_json_dicts() == [
        {"ad_variant_id": "ad_124", "scope": {"scope_id": "scope_26"}, "allocation_usd": 84},
        {"ad_variant_id": "ad_123", "scope": {"scope_id": "scope_07"}, "allocation_usd": 86},
    ]
    assert plan_27.unallocated_budget_output == 27


# --- 5. Full-block reservations (max_confirmed_outcomes & net_value) ---


def test_full_block_reservations_scored_cases(store: DataStore) -> None:
    # case_54: max_confirmed_outcomes indivisible blocks in California (scope_336: ad_41=$150, ad_42=$71)
    plan_54 = allocate_case(store, "case_54")
    assert plan_54.mode == "reservation_exclusive"
    assert len(plan_54.allocations) <= 1
    if plan_54.allocations:
        alloc = plan_54.allocations[0]
        assert alloc.allocation_usd in (150.0, 71.0)
        assert plan_54.unallocated_budget_usd == round(160.0 - alloc.allocation_usd, 2)

    # case_59: net_value full-budget reservation alternatives ($135) with incentive_cost_usd=0.55
    plan_59 = allocate_case(store, "case_59")
    assert plan_59.mode == "reservation_exclusive"
    assert len(plan_59.allocations) <= 1
    for cand in plan_59.candidates:
        if cand.eligible:
            assert cand.projected_outcomes is not None
            assert cand.projected_net_value is not None and cand.projected_net_value > 0

    # If positive net value fails on all reservation blocks -> nothing allocated
    plan_59_unprofitable = allocate_case(
        store,
        "case_59",
        options=AllocationOptions(
            per_ad_outcome_values={"ad_101": 1.0, "ad_102": 1.0, "ad_103": 1.0, "ad_104": 1.0, "ad_106": 1.0},
            reservation_mode=True,
            require_positive_net_value=True,
        ),
    )
    # Wait: ad-limit_737 limit_contribs applies if per_ad_outcome_values doesn't override limit_contribs?
    # Let's verify explicit reservation_blocks with low unit contribution produces empty allocation
    from src.allocator import ReservationBlockSpec

    blocks = {
        (c.scope_id, c.ad_id): ReservationBlockSpec(
            scope_id=c.scope_id,
            ad_id=c.ad_id,
            price_usd=135.0,
            unit_contribution_usd=1.0,
        )
        for c in plan_59.candidates
    }
    plan_59_zero = allocate_case(
        store,
        "case_59",
        options=AllocationOptions(
            reservation_mode=True,
            require_positive_net_value=True,
            reservation_blocks=blocks,
        ),
    )
    assert plan_59_zero.allocations == ()
    assert plan_59_zero.unallocated_budget_output == 135


# --- 6. Test-budget and deadline feasibility ---


def test_test_feasibility_case_636_637_and_timed_schedule(store: DataStore) -> None:
    spec_25 = TestSpec(per_arm_media_usd=25.0, num_arms=2, setup_fee_usd=0.0)

    plan_636 = allocate_case(
        store, "case_636", options=AllocationOptions(test_spec=spec_25)
    )
    assert plan_636.unallocated_budget_output == 60
    assert plan_636.test_feasibility is not None
    assert plan_636.test_feasibility.estimated_cost_usd == 50.0
    assert plan_636.test_feasibility.available_for_test_usd == 60.0
    assert plan_636.test_feasibility.shortfall_usd == 0.0
    assert plan_636.test_feasibility.fits_budget is True
    assert plan_636.test_feasibility.is_feasible is True

    plan_637 = allocate_case(
        store, "case_637", options=AllocationOptions(test_spec=spec_25)
    )
    assert plan_637.unallocated_budget_output == 30
    assert plan_637.test_feasibility is not None
    assert plan_637.test_feasibility.estimated_cost_usd == 50.0
    assert plan_637.test_feasibility.available_for_test_usd == 30.0
    assert plan_637.test_feasibility.shortfall_usd == 20.0
    assert plan_637.test_feasibility.fits_budget is False
    assert plan_637.test_feasibility.is_feasible is False

    # Timed schedule with sample size check (e.g. ad-limit_10 & ad-limit_701 patterns)
    timed_ok = evaluate_test_feasibility(
        TestSpec(
            per_arm_media_usd=22.0,
            num_arms=2,
            setup_fee_usd=6.0,
            start_date=date(2026, 1, 28),
            recipients_per_arm=15,
            total_available_per_arm=34,
            daily_capacity_per_arm=18,
            review_days=2,
            result_needed_by=date(2026, 2, 1),
        ),
        available_for_test_usd=55.0,
    )
    assert timed_ok.estimated_cost_usd == 50.0
    assert timed_ok.delivery_days == 1
    assert timed_ok.result_date == date(2026, 1, 31)
    assert timed_ok.fits_deadline is True
    assert timed_ok.fits_sample_size is True
    assert timed_ok.is_feasible is True

    # Accelerated slot from ad-limit_701: needs 16 per arm, only 13 available -> infeasible
    infeasible_sample = evaluate_test_feasibility(
        TestSpec(
            total_cost_override_usd=22.0,
            start_date=date(2026, 2, 22),
            recipients_per_arm=16,
            total_available_per_arm=13,
            daily_capacity_per_arm=16,
            review_days=2,
            result_needed_by=date(2026, 2, 25),
        ),
        available_for_test_usd=30.0,
    )
    assert infeasible_sample.fits_budget is True
    assert infeasible_sample.fits_deadline is True
    assert infeasible_sample.fits_sample_size is False
    assert infeasible_sample.is_feasible is False


# --- 7. Compare allocations_json and unallocated_budget_usd against all 37 sample outputs ---


def test_all_37_sample_outputs_allocations_and_unallocated_match(store: DataStore) -> None:
    cfg = get_config(validate=True)
    with cfg.sample_output_csv.open("r", encoding="utf-8", newline="") as handle:
        sample_rows = list(csv.DictReader(handle))

    assert len(sample_rows) == 37

    for row in sample_rows:
        case_id = row["case_id"]
        exp_allocs = json.loads(row["allocations_json"])
        exp_unalloc = float(row["unallocated_budget_usd"])

        plan = allocate_case(store, case_id)
        got_allocs = plan.to_allocations_json_dicts()

        assert plan.unallocated_budget_usd == pytest.approx(exp_unalloc, abs=1e-6), (
            f"{case_id} unallocated mismatch: got {plan.unallocated_budget_usd}, expected {exp_unalloc}"
        )

        # Verify exact (scope_id, ad_variant_id) -> allocation_usd map and total
        got_map = {(a["scope"]["scope_id"], a["ad_variant_id"]): a["allocation_usd"] for a in got_allocs}
        exp_map = {(a["scope"]["scope_id"], a["ad_variant_id"]): a["allocation_usd"] for a in exp_allocs}
        assert got_map == exp_map, f"{case_id} allocation map mismatch: got {got_allocs}, expected {exp_allocs}"
        assert len(got_allocs) == len(exp_allocs)
