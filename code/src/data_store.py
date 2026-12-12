"""Read-only repository loader and typed index over CSVs, SQLite DBs, and campaign briefs."""

from __future__ import annotations

import csv
import re
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Callable, Optional, TypeVar

from .config import ProjectConfig, get_config
from .models import (
    ABTestRecord,
    Ad,
    AdLimit,
    CampaignBrief,
    CaseScope,
    DeliveryRecord,
    MarketingRequest,
    OutcomeReport,
    SecondaryReport,
    VideoSegmentMetric,
)

T = TypeVar("T")

_CAMPAIGN_ID_RE = re.compile(r"\*\*Campaign ID\*\*\s*`([^`]+)`")
_USD_AMOUNT_RE = re.compile(r"USD\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)


def _read_sqlite_rows(db_path: Path, table_name: str) -> list[dict[str, object]]:
    """Open a SQLite database strictly in read-only mode and return all rows as dicts."""
    uri = f"{db_path.resolve().as_uri()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(f'SELECT * FROM "{table_name}"').fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def _parse_campaign_brief(path: Path) -> CampaignBrief:
    """Parse structured fields from a campaign brief markdown file."""
    raw = path.read_text(encoding="utf-8")
    lines = [line.strip() for line in raw.splitlines()]

    title = ""
    brand = ""
    for line in lines:
        if line.startswith("# "):
            title = line[2:].strip()
            brand = title.split("·", 1)[0].strip() if "·" in title else title
            break

    match = _CAMPAIGN_ID_RE.search(raw)
    if not match:
        raise ValueError(f"Missing Campaign ID in brief: {path}")
    campaign_id = match.group(1).strip()

    sections: dict[str, list[str]] = defaultdict(list)
    current_section: Optional[str] = None
    for line in lines:
        if line.startswith("## "):
            current_section = line[3:].strip().lower()
        elif current_section and line:
            sections[current_section].append(line)

    about = " ".join(sections.get("what the campaign is about", []))
    primary_metric = ""
    qualifying_outcome = ""
    for item in sections.get("success criteria", []):
        if item.startswith("- **Primary metric**"):
            primary_metric = item.removeprefix("- **Primary metric**").strip()
        elif item.startswith("- **Qualifying outcome**"):
            qualifying_outcome = item.removeprefix("- **Qualifying outcome**").strip()

    total_budget_text: Optional[str] = None
    total_budget_usd: Optional[float] = None
    testing_allowance_text: Optional[str] = None
    testing_allowance_usd: Optional[float] = None
    decision_deadline_text: Optional[str] = None
    for item in sections.get("budget", []):
        if item.startswith("- **Total budget**"):
            total_budget_text = item.removeprefix("- **Total budget**").strip()
            m = _USD_AMOUNT_RE.search(total_budget_text)
            if m:
                total_budget_usd = float(m.group(1))
        elif item.startswith("- **Testing allowance**"):
            testing_allowance_text = item.removeprefix("- **Testing allowance**").strip()
            m = _USD_AMOUNT_RE.search(testing_allowance_text)
            if m:
                testing_allowance_usd = float(m.group(1))
        elif item.startswith("- **Decision deadline**"):
            decision_deadline_text = item.removeprefix("- **Decision deadline**").strip()

    return CampaignBrief(
        campaign_id=campaign_id,
        title=title,
        brand=brand,
        about=about,
        primary_metric=primary_metric,
        qualifying_outcome=qualifying_outcome,
        total_budget_text=total_budget_text,
        total_budget_usd=total_budget_usd,
        testing_allowance_text=testing_allowance_text,
        testing_allowance_usd=testing_allowance_usd,
        decision_deadline_text=decision_deadline_text,
        source_path=path,
        raw_markdown=raw,
    )


def _load_requests_csv(csv_path: Path) -> list[MarketingRequest]:
    """Load marketing requests from a CSV file and reject duplicate case_ids."""
    requests: list[MarketingRequest] = []
    seen_case_ids: set[str] = set()
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            req = MarketingRequest.model_validate(row)
            if req.case_id in seen_case_ids:
                raise ValueError(f"Duplicate case_id {req.case_id!r} in {csv_path}")
            seen_case_ids.add(req.case_id)
            requests.append(req)
    return requests


def _index_unique(
    items: list[T],
    key_fn: Callable[[T], object],
    entity_label: str,
) -> dict[object, T]:
    """Build a unique-key lookup dictionary, raising ValueError on duplicates."""
    index: dict[object, T] = {}
    for item in items:
        key = key_fn(item)
        if key in index:
            raise ValueError(f"Duplicate {entity_label} key detected: {key!r}")
        index[key] = item
    return index


class DataStore:
    """In-memory, read-only indexed repository across all challenge inputs."""

    def __init__(self, config: ProjectConfig) -> None:
        self.config = config

        # Requests
        self._scored_requests = _load_requests_csv(config.marketing_requests_csv)
        self._sample_requests = _load_requests_csv(config.sample_marketing_requests_csv)
        self._requests_by_case_id: dict[str, MarketingRequest] = {}
        self._requests_by_campaign_id: dict[str, list[MarketingRequest]] = defaultdict(list)
        for req in [*self._scored_requests, *self._sample_requests]:
            if req.case_id in self._requests_by_case_id:
                raise ValueError(
                    f"Overlapping case_id across scored and sample CSVs: {req.case_id!r}"
                )
            self._requests_by_case_id[req.case_id] = req
            self._requests_by_campaign_id[req.campaign_id].append(req)

        # Campaign briefs
        briefs = [
            _parse_campaign_brief(path)
            for path in sorted(config.campaign_briefs_dir.glob("*.md"))
        ]
        self._briefs_by_campaign_id: dict[str, CampaignBrief] = _index_unique(
            briefs, lambda b: b.campaign_id, "campaign_brief"
        )  # type: ignore[assignment]

        # SQLite tables (read-only)
        self._ads = [
            Ad.model_validate(row)
            for row in _read_sqlite_rows(config.ads_db, "ads")
        ]
        self._ads_by_id: dict[str, Ad] = _index_unique(
            self._ads, lambda a: a.ad_id, "ad_id"
        )  # type: ignore[assignment]
        self._ads_by_campaign_id: dict[str, list[Ad]] = defaultdict(list)
        for ad in self._ads:
            self._ads_by_campaign_id[ad.campaign_id].append(ad)

        self._scopes = [
            CaseScope.model_validate(row)
            for row in _read_sqlite_rows(config.case_scopes_db, "case_scopes")
        ]
        self._scopes_by_id: dict[str, CaseScope] = _index_unique(
            self._scopes, lambda s: s.scope_id, "scope_id"
        )  # type: ignore[assignment]
        self._scopes_by_case_id: dict[str, list[CaseScope]] = defaultdict(list)
        self._peer_scopes: list[CaseScope] = []
        for scope in self._scopes:
            if scope.case_id is None:
                self._peer_scopes.append(scope)
            else:
                self._scopes_by_case_id[scope.case_id].append(scope)

        self._deliveries = [
            DeliveryRecord.model_validate(row)
            for row in _read_sqlite_rows(config.delivery_report_db, "delivery_report")
        ]
        self._deliveries_by_id: dict[str, DeliveryRecord] = _index_unique(
            self._deliveries, lambda d: d.delivery_id, "delivery_id"
        )  # type: ignore[assignment]
        self._deliveries_by_scope_id: dict[str, list[DeliveryRecord]] = defaultdict(list)
        self._deliveries_by_ad_id: dict[str, list[DeliveryRecord]] = defaultdict(list)
        self._deliveries_by_scope_and_ad: dict[tuple[str, str], list[DeliveryRecord]] = defaultdict(list)
        for delivery in self._deliveries:
            self._deliveries_by_scope_id[delivery.scope_id].append(delivery)
            self._deliveries_by_ad_id[delivery.ad_id].append(delivery)
            self._deliveries_by_scope_and_ad[(delivery.scope_id, delivery.ad_id)].append(delivery)

        self._outcome_reports = [
            OutcomeReport.model_validate(row)
            for row in _read_sqlite_rows(config.outcome_reports_db, "outcome_reports")
        ]
        _index_unique(self._outcome_reports, lambda r: r.report_id, "outcome_report.report_id")
        self._outcome_reports_by_delivery_id: dict[str, list[OutcomeReport]] = defaultdict(list)
        for rep in self._outcome_reports:
            self._outcome_reports_by_delivery_id[rep.delivery_id].append(rep)

        self._secondary_reports = [
            SecondaryReport.model_validate(row)
            for row in _read_sqlite_rows(config.secondary_reports_db, "secondary_reports")
        ]
        _index_unique(self._secondary_reports, lambda r: r.report_id, "secondary_report.report_id")
        self._secondary_reports_by_delivery_id: dict[str, list[SecondaryReport]] = defaultdict(list)
        for sec in self._secondary_reports:
            self._secondary_reports_by_delivery_id[sec.delivery_id].append(sec)

        self._ad_limits = [
            AdLimit.model_validate(row)
            for row in _read_sqlite_rows(config.ad_limits_db, "ad_limits")
        ]
        _index_unique(self._ad_limits, lambda l: l.limit_id, "ad_limit.limit_id")
        self._ad_limits_by_scope_id: dict[str, list[AdLimit]] = defaultdict(list)
        self._ad_limits_by_scope_and_ad: dict[tuple[str, str], list[AdLimit]] = defaultdict(list)
        for lim in self._ad_limits:
            self._ad_limits_by_scope_id[lim.scope_id].append(lim)
            self._ad_limits_by_scope_and_ad[(lim.scope_id, lim.ad_id)].append(lim)

        self._ab_tests = [
            ABTestRecord.model_validate(row)
            for row in _read_sqlite_rows(config.ab_tests_db, "ab_tests")
        ]
        _index_unique(
            self._ab_tests,
            lambda a: (a.comparison_id, a.arm_id, a.delivery_id),
            "ab_test.(comparison_id, arm_id, delivery_id)",
        )
        self._ab_tests_by_comparison_id: dict[str, list[ABTestRecord]] = defaultdict(list)
        self._ab_tests_by_delivery_id: dict[str, list[ABTestRecord]] = defaultdict(list)
        for ab in self._ab_tests:
            self._ab_tests_by_comparison_id[ab.comparison_id].append(ab)
            self._ab_tests_by_delivery_id[ab.delivery_id].append(ab)

        self._video_segments = [
            VideoSegmentMetric.model_validate(row)
            for row in _read_sqlite_rows(
                config.video_segment_metrics_db, "video_segment_metrics"
            )
        ]
        _index_unique(
            self._video_segments,
            lambda v: v.segment_report_id,
            "video_segment_metrics.segment_report_id",
        )
        self._video_segments_by_delivery_id: dict[str, list[VideoSegmentMetric]] = defaultdict(list)
        for seg in self._video_segments:
            self._video_segments_by_delivery_id[seg.delivery_id].append(seg)
        for seg_list in self._video_segments_by_delivery_id.values():
            seg_list.sort(key=lambda s: s.segment_start_ms)

    @classmethod
    def from_config(cls, config: ProjectConfig | None = None) -> DataStore:
        """Construct a validated DataStore from a ProjectConfig (or default project root)."""
        resolved = config or get_config(validate=True)
        resolved.validate()
        return cls(resolved)

    # --- Request accessors ---

    def get_scored_requests(self) -> list[MarketingRequest]:
        return list(self._scored_requests)

    def get_sample_requests(self) -> list[MarketingRequest]:
        return list(self._sample_requests)

    def get_all_requests(self) -> list[MarketingRequest]:
        return [*self._scored_requests, *self._sample_requests]

    def get_request_by_case_id(self, case_id: str) -> Optional[MarketingRequest]:
        return self._requests_by_case_id.get(case_id)

    def get_requests_by_campaign_id(self, campaign_id: str) -> list[MarketingRequest]:
        return list(self._requests_by_campaign_id.get(campaign_id, ()))

    # --- Campaign brief accessors ---

    def get_campaign_brief(self, campaign_id: str) -> Optional[CampaignBrief]:
        return self._briefs_by_campaign_id.get(campaign_id)

    def get_all_campaign_briefs(self) -> dict[str, CampaignBrief]:
        return dict(self._briefs_by_campaign_id)

    # --- Ad & media accessors ---

    def get_ad(self, ad_id: str) -> Optional[Ad]:
        return self._ads_by_id.get(ad_id)

    def get_all_ads(self) -> list[Ad]:
        return list(self._ads)

    def get_ads_by_campaign_id(
        self, campaign_id: str, include_peer: bool = True
    ) -> list[Ad]:
        ads = self._ads_by_campaign_id.get(campaign_id, ())
        if include_peer:
            return list(ads)
        return [ad for ad in ads if ad.ad_source == "campaign"]

    def get_media_paths_for_ad(self, ad_id: str) -> list[Path]:
        ad = self._ads_by_id.get(ad_id)
        if ad is None:
            return []
        return [self.config.dataset_dir / rel for rel in ad.media_paths]

    # --- Scope accessors ---

    def get_scope(self, scope_id: str) -> Optional[CaseScope]:
        return self._scopes_by_id.get(scope_id)

    def get_all_scopes(self) -> list[CaseScope]:
        return list(self._scopes)

    def get_scopes_by_case_id(self, case_id: str) -> list[CaseScope]:
        return list(self._scopes_by_case_id.get(case_id, ()))

    def get_peer_scopes(self) -> list[CaseScope]:
        return list(self._peer_scopes)

    # --- Delivery accessors ---

    def get_delivery(self, delivery_id: str) -> Optional[DeliveryRecord]:
        return self._deliveries_by_id.get(delivery_id)

    def get_all_deliveries(self) -> list[DeliveryRecord]:
        return list(self._deliveries)

    def get_deliveries_by_scope_id(self, scope_id: str) -> list[DeliveryRecord]:
        return list(self._deliveries_by_scope_id.get(scope_id, ()))

    def get_deliveries_by_ad_id(self, ad_id: str) -> list[DeliveryRecord]:
        return list(self._deliveries_by_ad_id.get(ad_id, ()))

    def get_deliveries_by_scope_and_ad(
        self, scope_id: str, ad_id: str
    ) -> list[DeliveryRecord]:
        return list(self._deliveries_by_scope_and_ad.get((scope_id, ad_id), ()))

    def get_deliveries_by_case_id(self, case_id: str) -> list[DeliveryRecord]:
        deliveries: list[DeliveryRecord] = []
        for scope in self.get_scopes_by_case_id(case_id):
            deliveries.extend(self.get_deliveries_by_scope_id(scope.scope_id))
        return deliveries

    # --- Outcome, secondary, limit, A/B test, and video segment accessors ---

    def get_outcome_reports_by_delivery_id(self, delivery_id: str) -> list[OutcomeReport]:
        return list(self._outcome_reports_by_delivery_id.get(delivery_id, ()))

    def get_all_outcome_reports(self) -> list[OutcomeReport]:
        return list(self._outcome_reports)

    def get_secondary_reports_by_delivery_id(
        self, delivery_id: str
    ) -> list[SecondaryReport]:
        return list(self._secondary_reports_by_delivery_id.get(delivery_id, ()))

    def get_all_secondary_reports(self) -> list[SecondaryReport]:
        return list(self._secondary_reports)

    def get_ad_limits_by_scope_id(self, scope_id: str) -> list[AdLimit]:
        return list(self._ad_limits_by_scope_id.get(scope_id, ()))

    def get_ad_limits_by_scope_and_ad(self, scope_id: str, ad_id: str) -> list[AdLimit]:
        return list(self._ad_limits_by_scope_and_ad.get((scope_id, ad_id), ()))

    def get_all_ad_limits(self) -> list[AdLimit]:
        return list(self._ad_limits)

    def get_ab_tests_by_comparison_id(self, comparison_id: str) -> list[ABTestRecord]:
        return list(self._ab_tests_by_comparison_id.get(comparison_id, ()))

    def get_ab_tests_by_delivery_id(self, delivery_id: str) -> list[ABTestRecord]:
        return list(self._ab_tests_by_delivery_id.get(delivery_id, ()))

    def get_all_ab_tests(self) -> list[ABTestRecord]:
        return list(self._ab_tests)

    def get_video_segments_by_delivery_id(
        self, delivery_id: str
    ) -> list[VideoSegmentMetric]:
        return list(self._video_segments_by_delivery_id.get(delivery_id, ()))

    def get_all_video_segments(self) -> list[VideoSegmentMetric]:
        return list(self._video_segments)

    # --- Referential integrity verification ---

    def find_referential_integrity_issues(self) -> list[str]:
        """Verify all logical cross-database joins and media file references."""
        issues: list[str] = []

        for req in self.get_all_requests():
            if req.campaign_id not in self._briefs_by_campaign_id:
                issues.append(
                    f"Request {req.case_id} references unknown campaign_id {req.campaign_id}"
                )
            if not self._scopes_by_case_id.get(req.case_id):
                issues.append(f"Request {req.case_id} has no rows in case_scopes")

        for scope in self._scopes:
            if scope.case_id is not None and scope.case_id not in self._requests_by_case_id:
                issues.append(
                    f"Scope {scope.scope_id} references unknown case_id {scope.case_id}"
                )

        for ad in self._ads:
            if ad.campaign_id not in self._briefs_by_campaign_id:
                issues.append(
                    f"Ad {ad.ad_id} references unknown campaign_id {ad.campaign_id}"
                )
            for rel_path in ad.media_paths:
                full_path = self.config.dataset_dir / rel_path
                if not full_path.is_file():
                    issues.append(
                        f"Ad {ad.ad_id} references missing media file: {rel_path}"
                    )

        for delivery in self._deliveries:
            scope = self._scopes_by_id.get(delivery.scope_id)
            if scope is None:
                issues.append(
                    f"Delivery {delivery.delivery_id} references unknown scope_id {delivery.scope_id}"
                )
            ad = self._ads_by_id.get(delivery.ad_id)
            if ad is None:
                issues.append(
                    f"Delivery {delivery.delivery_id} references unknown ad_id {delivery.ad_id}"
                )
            if scope is not None and ad is not None:
                if scope.case_id is None and ad.ad_source != "peer":
                    issues.append(
                        f"Peer scope delivery {delivery.delivery_id} uses non-peer ad {ad.ad_id}"
                    )
                if scope.case_id is not None:
                    if ad.ad_source != "campaign":
                        issues.append(
                            f"Client scope delivery {delivery.delivery_id} uses peer ad {ad.ad_id}"
                        )
                    req = self._requests_by_case_id.get(scope.case_id)
                    if req is not None and req.campaign_id != ad.campaign_id:
                        issues.append(
                            f"Delivery {delivery.delivery_id} campaign mismatch: "
                            f"{req.campaign_id} != {ad.campaign_id}"
                        )

        for rep in self._outcome_reports:
            if rep.delivery_id not in self._deliveries_by_id:
                issues.append(
                    f"OutcomeReport {rep.report_id} references unknown delivery_id {rep.delivery_id}"
                )

        for sec in self._secondary_reports:
            if sec.delivery_id not in self._deliveries_by_id:
                issues.append(
                    f"SecondaryReport {sec.report_id} references unknown delivery_id {sec.delivery_id}"
                )

        for lim in self._ad_limits:
            if lim.scope_id not in self._scopes_by_id:
                issues.append(
                    f"AdLimit {lim.limit_id} references unknown scope_id {lim.scope_id}"
                )
            if lim.ad_id not in self._ads_by_id:
                issues.append(
                    f"AdLimit {lim.limit_id} references unknown ad_id {lim.ad_id}"
                )

        for ab in self._ab_tests:
            if ab.delivery_id not in self._deliveries_by_id:
                issues.append(
                    f"ABTest {ab.comparison_id}/{ab.arm_id} references unknown delivery_id {ab.delivery_id}"
                )

        for seg in self._video_segments:
            if seg.delivery_id not in self._deliveries_by_id:
                issues.append(
                    f"VideoSegment {seg.segment_report_id} references unknown delivery_id {seg.delivery_id}"
                )

        return issues
