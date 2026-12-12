"""Phase 5 tests for rule_extractor.py and media_inspector.py."""

from __future__ import annotations

from datetime import date
from pathlib import Path
import sys

import pytest

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from src.allocator import allocate_case, evaluate_test_feasibility
from src.config import get_config
from src.data_store import DataStore
from src.media_inspector import (
    MediaInspector,
    VisionInspectionOutput,
    analyze_video_segments,
    format_timestamp_range,
    should_inspect_media,
)
from src.models import Ad, MarketingRequest
from src.rule_extractor import UnresolvedRulePayload, extract_case_rules


@pytest.fixture(scope="module")
def store() -> DataStore:
    return DataStore.from_config(get_config(validate=True))


class _StubVisionBackend:
    def __init__(self) -> None:
        self.calls: list[tuple[str, int, str]] = []

    def inspect_images(
        self, ad: Ad, image_paths: list[Path], prompt_context: str
    ) -> VisionInspectionOutput:
        self.calls.append((ad.ad_id, len(image_paths), prompt_context))
        return VisionInspectionOutput(
            visual_summary=f"Inspected {len(image_paths)} asset(s) for {ad.ad_id}.",
            detected_elements=("product_shot", "cta_button"),
            compliance_matches={"asset_readable": True},
        )


class _StubLLMRuleFallback:
    def __init__(self, payload: UnresolvedRulePayload) -> None:
        self.payload = payload
        self.call_count = 0

    def extract_rules(self, request: MarketingRequest, active_limit_reasons: dict) -> UnresolvedRulePayload:
        self.call_count += 1
        return self.payload


# --- 1. Rule Extractor: Per-ad values, incentives, and reservations ---


def test_extract_per_ad_values_and_incentive_netting(store: DataStore) -> None:
    # case_36: "$22 per qualifying unit for ad_09 and $25 for ad_11. These amounts already reflect returns and offer credits."
    rules_36 = extract_case_rules(store, "case_36")
    assert rules_36.per_ad_outcome_values == {"ad_09": 22.0, "ad_11": 25.0}
    assert rules_36.incentive_already_netted is True
    assert rules_36.used_llm_fallback is False

    # case_59: full $135 reservation blocks with incentive_cost_usd=0.55 not netted
    rules_59 = extract_case_rules(store, "case_59")
    assert rules_59.reservation_mode is True
    assert rules_59.require_positive_net_value is True
    assert rules_59.incentive_already_netted is False
    assert len(rules_59.limit_contributions) >= 2
    assert any(b.price_usd == 135.0 for b in rules_59.reservation_blocks.values())

    # Integrate extracted rules into allocate_case() cleanly
    plan_59 = allocate_case(store, "case_59", options=rules_59.to_allocation_options())
    assert plan_59.mode == "reservation_exclusive"
    assert len(plan_59.allocations) <= 1


def test_extract_indivisible_reservation_blocks_and_prices(store: DataStore) -> None:
    rules_54 = extract_case_rules(store, "case_54")
    assert rules_54.reservation_mode is True
    prices = {k[1]: v.price_usd for k, v in rules_54.reservation_blocks.items()}
    assert prices["ad_41"] == 150.0
    assert prices["ad_42"] == 71.0


# --- 2. Rule Extractor: Test costs, setup fees, capacity, and deadlines ---


def test_extract_test_costs_and_timing_constraints(store: DataStore) -> None:
    # case_88 -> ad-limit_13: $22/arm + $6 setup, Jan 28 slot, 15 recipients, 34 avail, 18/day, 2 review days, Jan 31 deadline
    rules_88 = extract_case_rules(store, "case_88")
    assert len(rules_88.test_specs) == 1
    spec_88 = rules_88.test_specs[0].spec
    assert spec_88.per_arm_media_usd == 22.0
    assert spec_88.setup_fee_usd == 6.0
    assert spec_88.start_date == date(2026, 1, 28)
    assert spec_88.recipients_per_arm == 15
    assert spec_88.total_available_per_arm == 34
    assert spec_88.daily_capacity_per_arm == 18
    assert spec_88.review_days == 2
    assert spec_88.result_needed_by == date(2026, 1, 31)

    feas = evaluate_test_feasibility(spec_88, available_for_test_usd=60.0)
    assert feas.estimated_cost_usd == 50.0
    assert feas.result_date == date(2026, 1, 31)
    assert feas.fits_deadline is True
    assert feas.fits_sample_size is True

    # case_459 -> ad-limit_701: two named slots (Standard vs Accelerated) + Feb 25 readout deadline
    rules_459 = extract_case_rules(store, "case_459")
    by_name = {ts.name: ts.spec for ts in rules_459.test_specs}
    assert set(by_name.keys()) == {"Standard", "Accelerated"}
    assert by_name["Standard"].total_cost_override_usd == 28.0
    assert by_name["Standard"].recipients_per_arm == 24
    assert by_name["Standard"].total_available_per_arm == 30
    assert by_name["Standard"].daily_capacity_per_arm == 12
    assert by_name["Standard"].result_needed_by == date(2026, 2, 25)

    assert by_name["Accelerated"].total_cost_override_usd == 22.0
    assert by_name["Accelerated"].recipients_per_arm == 16
    assert by_name["Accelerated"].total_available_per_arm == 13
    assert by_name["Accelerated"].daily_capacity_per_arm == 16

    # case_598: $20/arm + $16 setup in question
    rules_598 = extract_case_rules(store, "case_598")
    assert len(rules_598.test_specs) == 1
    assert rules_598.test_specs[0].spec.per_arm_media_usd == 20.0
    assert rules_598.test_specs[0].spec.setup_fee_usd == 16.0


# --- 3. Rule Extractor: Creative restrictions, blocked ads, and LLM fallback discipline ---


def test_detect_creative_restrictions_and_blocked_scope_ads(store: DataStore) -> None:
    # case_17: ad-limit_02, ad-limit_03, ad-limit_04 block cross-market parlour copy with max_spend_usd=0.0
    rules_17 = extract_case_rules(store, "case_17")
    assert ("scope_114", "ad_71") in rules_17.blocked_scope_ads
    assert ("scope_114", "ad_74") in rules_17.blocked_scope_ads
    assert ("scope_63", "ad_72") in rules_17.blocked_scope_ads
    assert len(rules_17.creative_restrictions) == 3
    assert all(r.requires_copy_check for r in rules_17.creative_restrictions)

    # case_454: visual finish creative restriction in active ad_limits.reason
    rules_454 = extract_case_rules(store, "case_454")
    assert any(r.requires_visual_check for r in rules_454.creative_restrictions)


def test_llm_fallback_only_called_when_deterministic_parsing_cannot_resolve(
    store: DataStore, tmp_path: Path
) -> None:
    # Deterministic case_36 must NOT invoke LLM fallback
    stub_unused = _StubLLMRuleFallback(UnresolvedRulePayload())
    rules_36 = extract_case_rules(store, "case_36", llm_fallback=stub_unused)
    assert rules_36.used_llm_fallback is False
    assert stub_unused.call_count == 0

    # Synthetic store or direct helper check when net_value lacks explicit contribution pattern
    from src.temporal import TemporalCaseSnapshot

    # Simulate a snapshot with no limit contributions and a question without dollar regex
    req = MarketingRequest(
        case_id="case_ambig",
        campaign_id="campaign_01",
        question="Maximize net value using the unpublished custom schedule.",
        as_of=date(2026, 6, 1),
        decision_deadline=date(2026, 6, 3),
        budget_usd=100.0,
        objective="net_value",
        success_event="ev",
        secondary_metric="sec",
        secondary_operator="<=",
        secondary_limit_pct=10.0,
    )

    class _MiniStore:
        def get_request_by_case_id(self, cid: str):
            return req if cid == "case_ambig" else None

    snap = TemporalCaseSnapshot(
        case_id="case_ambig",
        as_of=req.as_of,
        decision_deadline=req.decision_deadline,
        outcome_reports_by_key={},
        secondary_reports_by_key={},
        ad_limits_by_key={},
        ab_tests=(),
        video_segments_by_delivery_id={},
    )
    stub_used = _StubLLMRuleFallback(
        UnresolvedRulePayload(per_ad_outcome_values={"ad_01": 19.0})
    )
    extracted = extract_case_rules(
        _MiniStore(),  # type: ignore[arg-type]
        "case_ambig",
        snapshot=snap,
        llm_fallback=stub_used,
    )
    assert extracted.used_llm_fallback is True
    assert stub_used.call_count == 1
    assert extracted.per_ad_outcome_values == {"ad_01": 19.0}


# --- 4. Media Inspector: Images, Carousels, Videos, Segments, Caching, Selective Triggering ---


def test_selective_media_triggering(store: DataStore) -> None:
    # case_02 is a pure numeric budget allocation with no creative/media question or restrictions
    req_02 = store.get_request_by_case_id("case_02")
    assert req_02 is not None
    rules_02 = extract_case_rules(store, "case_02")
    inspector = MediaInspector()
    report_02 = inspector.inspect_case_media(store, "case_02", extracted_rules=rules_02)
    assert report_02.inspection_triggered is False
    assert report_02.ads_inspected == ()

    # case_34 explicitly asks for video timestamps -> triggered
    report_34 = inspector.inspect_case_media(store, "case_34")
    assert report_34.inspection_triggered is True
    assert len(report_34.ads_inspected) == 1


def test_image_carousel_and_caching(store: DataStore, tmp_path: Path) -> None:
    backend = _StubVisionBackend()
    cache_file = tmp_path / "vision_cache.json"
    inspector = MediaInspector(vision_backend=backend, cache_path=cache_file)

    # Single image ad (ad_28)
    ad_28 = store.get_ad("ad_28")
    assert ad_28 is not None
    insp_28 = inspector.inspect_ad(store, ad_28, prompt_context="Check image")
    assert insp_28.media_type == "image"
    assert insp_28.visual_inspection_performed is True
    assert insp_28.from_cache is False
    assert len(backend.calls) == 1

    # Carousel ad (ad_36 has 8 JPG images)
    ad_36 = store.get_ad("ad_36")
    assert ad_36 is not None and len(ad_36.media_paths) == 8
    insp_36 = inspector.inspect_ad(store, ad_36, prompt_context="Check carousel")
    assert insp_36.media_type == "carousel"
    assert insp_36.visual_inspection_performed is True
    assert backend.calls[-1] == ("ad_36", 8, "Check carousel")

    # Second inspection in same instance hits memory cache
    insp_36_mem = inspector.inspect_ad(store, ad_36, prompt_context="Check carousel")
    assert insp_36_mem.from_cache is True
    assert len(backend.calls) == 2

    # Fresh MediaInspector with same disk cache file avoids backend call
    backend2 = _StubVisionBackend()
    inspector2 = MediaInspector(vision_backend=backend2, cache_path=cache_file)
    insp_36_disk = inspector2.inspect_ad(store, ad_36, prompt_context="Check carousel")
    assert insp_36_disk.from_cache is True
    assert insp_36_disk.visual_summary == insp_36.visual_summary
    assert len(backend2.calls) == 0


def test_video_frame_extraction_and_segment_analysis(store: DataStore) -> None:
    assert format_timestamp_range(0, 3000) == "00:00–00:03"
    assert format_timestamp_range(4000, 7800) == "00:04–00:07.8"

    backend = _StubVisionBackend()
    inspector = MediaInspector(vision_backend=backend)
    report_34 = inspector.inspect_case_media(store, "case_34")
    assert len(report_34.ads_inspected) == 1
    insp = report_34.ads_inspected[0]
    assert insp.media_type == "video"
    assert insp.video_duration_sec == pytest.approx(10.005, abs=0.05)
    assert insp.visual_inspection_performed is True
    assert len(insp.extracted_frame_timestamps_sec) == 4

    # Verify video_segment_metrics calculation matches case_34 CTA rates (5.28 vs 0.71 per 100)
    assert len(insp.video_analyses) == 1
    va = insp.video_analyses[0]
    assert va.strongest_cta_segment is not None
    assert va.strongest_cta_segment.segment_report_id == "video-segment_473"
    assert va.strongest_cta_segment.cta_rate_per_100 == 5.28
    assert va.weakest_cta_segment is not None
    assert va.weakest_cta_segment.segment_report_id == "video-segment_443"
    assert va.weakest_cta_segment.cta_rate_per_100 == 0.71
    assert any("00:04–00:07.8" in (f.reference or "") for f in insp.findings)


def test_missing_and_unreadable_media_no_hallucinations(tmp_path: Path) -> None:
    # Build a minimal store-like stub pointing at tmp_path
    corrupt_jpg = tmp_path / "corrupt.jpg"
    corrupt_jpg.write_bytes(b"NOT_A_JPEG_FILE")

    class _FakeConfig:
        dataset_dir = tmp_path

    class _FakeStore:
        config = _FakeConfig()

        def get_media_paths_for_ad(self, ad_id: str) -> list[Path]:
            if ad_id == "ad_missing":
                return [tmp_path / "does_not_exist.jpg"]
            return [corrupt_jpg]

    backend = _StubVisionBackend()
    inspector = MediaInspector(vision_backend=backend)

    ad_missing = Ad(
        ad_id="ad_missing",
        campaign_id="campaign_01",
        media_path="does_not_exist.jpg",
        ad_source="campaign",
        brand="Test",
    )
    res_missing = inspector.inspect_ad(_FakeStore(), ad_missing)  # type: ignore[arg-type]
    assert res_missing.status == "unavailable"
    assert res_missing.visual_inspection_performed is False
    assert res_missing.visual_summary is None
    assert res_missing.missing_files == ("does_not_exist.jpg",)
    assert len(backend.calls) == 0

    ad_corrupt = Ad(
        ad_id="ad_corrupt",
        campaign_id="campaign_01",
        media_path="corrupt.jpg",
        ad_source="campaign",
        brand="Test",
    )
    res_corrupt = inspector.inspect_ad(_FakeStore(), ad_corrupt)  # type: ignore[arg-type]
    assert res_corrupt.status == "unavailable"
    assert res_corrupt.visual_inspection_performed is False
    assert res_corrupt.unreadable_files == ("corrupt.jpg",)
    assert len(backend.calls) == 0
