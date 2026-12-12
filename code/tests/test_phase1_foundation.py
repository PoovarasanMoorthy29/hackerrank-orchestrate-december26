"""Phase 1 tests for config.py, models.py, and data_store.py."""

from __future__ import annotations

import csv
import sqlite3
from pathlib import Path
import sys

import pytest
from pydantic import ValidationError

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from src.config import ProjectConfig, get_config, resolve_project_root
from src.data_store import DataStore, _load_requests_csv, _read_sqlite_rows
from src.models import (
    Ad,
    AdLimit,
    CaseScope,
    MarketingRequest,
    OutcomeReport,
    SecondaryReport,
    VideoSegmentMetric,
)


@pytest.fixture(scope="module")
def store() -> DataStore:
    cfg = get_config(validate=True)
    return DataStore.from_config(cfg)


# --- 1. Configuration & File Existence Tests ---


def test_config_paths_exist_and_no_hardcoded_root() -> None:
    root = resolve_project_root()
    cfg = ProjectConfig(project_root=root)
    cfg.validate()

    assert cfg.project_root == root
    assert cfg.dataset_dir.is_dir()
    assert cfg.campaign_briefs_dir.is_dir()
    assert cfg.media_dir.is_dir()
    assert cfg.marketing_requests_csv.is_file()
    assert cfg.sample_marketing_requests_csv.is_file()
    assert cfg.sample_output_csv.is_file()
    assert cfg.output_template_csv.is_file()
    assert cfg.output_json_guide_md.is_file()
    assert len(cfg.sqlite_databases) == 8
    for db_path in cfg.sqlite_databases.values():
        assert db_path.is_file()


def test_config_validation_fails_on_missing_directory(tmp_path: Path) -> None:
    cfg = ProjectConfig(project_root=tmp_path)
    with pytest.raises(FileNotFoundError):
        cfg.validate()


# --- 2. Pydantic Model Validation Tests ---


def test_marketing_request_parses_empty_optional_floats() -> None:
    req = MarketingRequest.model_validate(
        {
            "case_id": "case_01",
            "campaign_id": "campaign_03",
            "question": "Test question?",
            "as_of": "2026-06-05",
            "decision_deadline": "2026-06-07",
            "budget_usd": "180.0",
            "objective": "cost_per_outcome",
            "success_event": "first_fulfilled_attributed_app_order",
            "outcome_value_usd": "",
            "incentive_cost_usd": "   ",
            "secondary_metric": "seven_day_uninstall_rate",
            "secondary_operator": "<=",
            "secondary_limit_pct": "10.0",
        }
    )
    assert req.outcome_value_usd is None
    assert req.incentive_cost_usd is None
    assert req.budget_usd == 180.0


def test_ad_normalizes_multiline_and_empty_media_paths() -> None:
    carousel = Ad.model_validate(
        {
            "ad_id": "ad_x",
            "campaign_id": "campaign_22",
            "ad_copy": None,
            "cta": None,
            "media_path": "media/a/1.jpg\nmedia/a/2.jpg\n",
            "ad_source": "campaign",
            "brand": "CHAGEE",
        }
    )
    assert carousel.media_paths == ("media/a/1.jpg", "media/a/2.jpg")
    assert carousel.ad_copy is None
    assert carousel.cta is None

    text_only = Ad.model_validate(
        {
            "ad_id": "ad_y",
            "campaign_id": "campaign_03",
            "ad_copy": "Copy",
            "cta": "Install Now",
            "media_path": "",
            "ad_source": "campaign",
            "brand": "Starbucks",
        }
    )
    assert text_only.media_paths == ()


def test_case_scope_and_report_invariants() -> None:
    with pytest.raises(ValidationError):
        CaseScope.model_validate(
            {
                "scope_id": "s1",
                "case_id": None,
                "country": "US",
                "audience": "peer",
                "platform": "Facebook",
                "channel": "facebook_feed",
                "eligible": 1,
                "max_spend_usd": None,
            }
        )

    with pytest.raises(ValidationError):
        OutcomeReport.model_validate(
            {
                "report_id": "r1",
                "delivery_id": "d1",
                "event": "ev",
                "stage": "outcome",
                "count": 5,
                "reported_on": "2026-01-10",
                "settles_on": "2026-01-12",
            }
        )

    with pytest.raises(ValidationError):
        SecondaryReport.model_validate(
            {
                "report_id": "sr1",
                "delivery_id": "d1",
                "metric": "m",
                "numerator": 10,
                "denominator": 5,
                "window_days": 7,
                "reported_on": "2026-01-10",
                "settles_on": None,
            }
        )

    with pytest.raises(ValidationError):
        AdLimit.model_validate(
            {
                "limit_id": "l1",
                "scope_id": "s1",
                "ad_id": "a1",
                "max_spend_usd": None,
                "remaining_capacity": None,
                "effective_on": "2026-01-10",
                "reported_on": "2026-01-10",
                "reason": "Missing both bounds",
            }
        )

    with pytest.raises(ValidationError):
        VideoSegmentMetric.model_validate(
            {
                "segment_report_id": "vs1",
                "delivery_id": "d1",
                "segment_start_ms": 3000,
                "segment_end_ms": 3000,
                "playbacks_at_start": 100,
                "playbacks_at_end": 50,
                "cta_clicks": 2,
                "reported_on": "2026-01-10",
            }
        )


# --- 3. DataStore Integration & Integrity Tests ---


def test_requests_and_briefs_counts(store: DataStore) -> None:
    scored = store.get_scored_requests()
    sample = store.get_sample_requests()
    briefs = store.get_all_campaign_briefs()

    assert len(scored) == 500
    assert len(sample) == 37
    assert len(store.get_all_requests()) == 537
    assert len(briefs) == 30

    expected_campaigns = {f"campaign_{i:02d}" for i in range(1, 31)}
    assert set(briefs.keys()) == expected_campaigns
    for cid, brief in briefs.items():
        assert brief.campaign_id == cid
        assert brief.about
        assert brief.primary_metric
        assert brief.qualifying_outcome
        assert brief.total_budget_usd is not None and brief.total_budget_usd > 0


def test_all_eight_sqlite_tables_loaded(store: DataStore) -> None:
    assert len(store.get_all_ads()) == 221
    assert len(store.get_all_scopes()) == 1239
    assert len(store.get_peer_scopes()) == 45
    assert len(store.get_all_deliveries()) == 2155
    assert len(store.get_all_outcome_reports()) == 4571
    assert len(store.get_all_secondary_reports()) == 2193
    assert len(store.get_all_ad_limits()) == 792
    assert len(store.get_all_ab_tests()) == 210
    assert len(store.get_all_video_segments()) == 594


def test_typed_retrievers_and_relationships(store: DataStore) -> None:
    req = store.get_request_by_case_id("case_01")
    assert req is not None
    assert req.campaign_id == "campaign_03"

    brief = store.get_campaign_brief("campaign_03")
    assert brief is not None
    assert brief.brand == "Starbucks"

    scopes = store.get_scopes_by_case_id("case_01")
    assert {s.scope_id for s in scopes} == {"scope_29", "scope_110"}

    deliveries = store.get_deliveries_by_case_id("case_01")
    assert {d.delivery_id for d in deliveries} == {
        "delivery_01",
        "delivery_02",
        "delivery_03",
        "delivery_04",
    }

    sa_deliveries = store.get_deliveries_by_scope_and_ad("scope_110", "ad_12")
    assert len(sa_deliveries) == 1
    assert sa_deliveries[0].delivery_id == "delivery_02"

    assert len(store.get_outcome_reports_by_delivery_id("delivery_01")) == 2
    assert len(store.get_secondary_reports_by_delivery_id("delivery_01")) == 1
    assert len(store.get_ad_limits_by_scope_and_ad("scope_110", "ad_12")) == 1
    assert len(store.get_ab_tests_by_delivery_id("delivery_01")) == 1
    assert len(store.get_ab_tests_by_comparison_id("ab-test_01")) == 2

    vsegs = store.get_video_segments_by_delivery_id("delivery_03")
    assert len(vsegs) == 4
    assert [v.segment_start_ms for v in vsegs] == sorted(
        v.segment_start_ms for v in vsegs
    )

    ad_13 = store.get_ad("ad_13")
    assert ad_13 is not None
    assert ad_13 in store.get_ads_by_campaign_id("campaign_03", include_peer=False)


def test_media_path_normalization_and_disk_coverage(store: DataStore) -> None:
    multiline_ads = [ad for ad in store.get_all_ads() if len(ad.media_paths) > 1]
    assert len(multiline_ads) == 6
    assert len({ad.raw_media_path for ad in multiline_ads}) == 3

    referenced_files: set[Path] = set()
    for ad in store.get_all_ads():
        paths = store.get_media_paths_for_ad(ad.ad_id)
        assert len(paths) == len(ad.media_paths)
        for p in paths:
            assert p.is_file(), f"Missing media file for {ad.ad_id}: {p}"
            referenced_files.add(p.resolve())

    disk_files = {
        p.resolve() for p in store.config.media_dir.rglob("*") if p.is_file()
    }
    assert referenced_files == disk_files
    assert len(disk_files) == 88


def test_no_orphan_references(store: DataStore) -> None:
    issues = store.find_referential_integrity_issues()
    assert issues == []


def test_duplicate_case_id_rejected_safely(tmp_path: Path) -> None:
    csv_path = tmp_path / "dup_requests.csv"
    fieldnames = [
        "case_id",
        "campaign_id",
        "question",
        "as_of",
        "decision_deadline",
        "budget_usd",
        "objective",
        "success_event",
        "outcome_value_usd",
        "incentive_cost_usd",
        "secondary_metric",
        "secondary_operator",
        "secondary_limit_pct",
    ]
    row = {
        "case_id": "case_dup",
        "campaign_id": "campaign_01",
        "question": "Q",
        "as_of": "2026-01-10",
        "decision_deadline": "2026-01-12",
        "budget_usd": "100",
        "objective": "cost_per_outcome",
        "success_event": "ev",
        "outcome_value_usd": "",
        "incentive_cost_usd": "",
        "secondary_metric": "m",
        "secondary_operator": "<=",
        "secondary_limit_pct": "10",
    }
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(row)
        writer.writerow(row)

    with pytest.raises(ValueError, match="Duplicate case_id"):
        _load_requests_csv(csv_path)


def test_sqlite_read_only_connection(tmp_path: Path) -> None:
    db_path = tmp_path / "ro_test.sqlite"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE sample (id TEXT PRIMARY KEY)")
    conn.execute("INSERT INTO sample VALUES ('1')")
    conn.commit()
    conn.close()

    rows = _read_sqlite_rows(db_path, "sample")
    assert rows == [{"id": "1"}]

    uri = f"{db_path.resolve().as_uri()}?mode=ro"
    ro_conn = sqlite3.connect(uri, uri=True)
    try:
        with pytest.raises(sqlite3.OperationalError):
            ro_conn.execute("INSERT INTO sample VALUES ('2')")
    finally:
        ro_conn.close()
