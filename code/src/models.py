"""Pydantic v2 data models aligned with the CSVs, campaign briefs, and SQLite tables."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def _empty_str_to_none(value: object) -> object:
    """Convert empty or whitespace-only strings to None for optional CSV/SQLite fields."""
    if isinstance(value, str) and value.strip() == "":
        return None
    return value


class StrictModel(BaseModel):
    """Base configuration shared across all dataset entity models."""

    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)


class MarketingRequest(StrictModel):
    """Row from marketing_requests.csv or sample_marketing_requests.csv."""

    case_id: str = Field(min_length=1)
    campaign_id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    as_of: date
    decision_deadline: date
    budget_usd: float = Field(ge=0)
    objective: Literal["cost_per_outcome", "net_value", "max_confirmed_outcomes"]
    success_event: str = Field(min_length=1)
    outcome_value_usd: Optional[float] = Field(default=None, ge=0)
    incentive_cost_usd: Optional[float] = Field(default=None, ge=0)
    secondary_metric: str = Field(min_length=1)
    secondary_operator: Literal["<=", ">="]
    secondary_limit_pct: float = Field(ge=0, le=100)

    @field_validator("outcome_value_usd", "incentive_cost_usd", mode="before")
    @classmethod
    def _parse_optional_float(cls, value: object) -> object:
        return _empty_str_to_none(value)


class CampaignBrief(StrictModel):
    """Parsed campaign brief from dataset/campaign_briefs/*.md."""

    campaign_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    brand: str = Field(min_length=1)
    about: str = Field(min_length=1)
    primary_metric: str = Field(min_length=1)
    qualifying_outcome: str = Field(min_length=1)
    total_budget_text: Optional[str] = None
    total_budget_usd: Optional[float] = Field(default=None, ge=0)
    testing_allowance_text: Optional[str] = None
    testing_allowance_usd: Optional[float] = Field(default=None, ge=0)
    decision_deadline_text: Optional[str] = None
    source_path: Path
    raw_markdown: str = Field(min_length=1)


class Ad(StrictModel):
    """Row from ads.sqlite (table: ads) with normalized media paths."""

    ad_id: str = Field(min_length=1)
    campaign_id: str = Field(min_length=1)
    ad_copy: Optional[str] = None
    cta: Optional[str] = None
    raw_media_path: str = ""
    media_paths: tuple[str, ...] = ()
    ad_source: Literal["campaign", "peer"]
    brand: str = Field(min_length=1)

    @field_validator("ad_copy", "cta", mode="before")
    @classmethod
    def _normalize_optional_text(cls, value: object) -> object:
        return _empty_str_to_none(value)

    @model_validator(mode="before")
    @classmethod
    def _normalize_media_paths(cls, data: object) -> object:
        if not isinstance(data, dict):
            return data
        updated = dict(data)
        raw = updated.get("raw_media_path")
        if raw is None and "media_path" in updated:
            raw = updated.pop("media_path")
        raw_str = "" if raw is None else str(raw).strip()
        updated["raw_media_path"] = raw_str
        if "media_paths" not in updated:
            updated["media_paths"] = tuple(
                line.strip() for line in raw_str.splitlines() if line.strip()
            )
        return updated


class CaseScope(StrictModel):
    """Row from case_scopes.sqlite (table: case_scopes)."""

    scope_id: str = Field(min_length=1)
    case_id: Optional[str] = None
    country: str = Field(min_length=1)
    region: Optional[str] = None
    audience: str = Field(min_length=1)
    platform: str = Field(min_length=1)
    channel: str = Field(min_length=1)
    device: Optional[str] = None
    os: Optional[str] = None
    language: Optional[str] = None
    age_band: Optional[str] = None
    eligible: Optional[bool] = None
    max_spend_usd: Optional[float] = Field(default=None, ge=0)

    @field_validator(
        "case_id",
        "region",
        "device",
        "os",
        "language",
        "age_band",
        mode="before",
    )
    @classmethod
    def _normalize_optional_str(cls, value: object) -> object:
        return _empty_str_to_none(value)

    @field_validator("eligible", mode="before")
    @classmethod
    def _parse_sqlite_bool(cls, value: object) -> object:
        if value is None:
            return None
        if isinstance(value, bool):
            return value
        if isinstance(value, int) and value in (0, 1):
            return bool(value)
        raise ValueError(f"Invalid eligible value: {value!r}")

    @model_validator(mode="after")
    def _validate_case_eligibility_invariant(self) -> CaseScope:
        if self.case_id is None:
            if self.eligible is not None or self.max_spend_usd is not None:
                raise ValueError(
                    "Peer scopes with case_id=None must have eligible=None and max_spend_usd=None"
                )
        elif self.eligible is None:
            raise ValueError(
                f"Client scope {self.scope_id} with case_id={self.case_id} must set eligible"
            )
        return self


class DeliveryRecord(StrictModel):
    """Row from delivery_report.sqlite (table: delivery_report)."""

    delivery_id: str = Field(min_length=1)
    scope_id: str = Field(min_length=1)
    delivery_date: date
    impressions: int = Field(ge=0)
    clicks: int = Field(ge=0)
    interactions: Optional[int] = Field(default=None, ge=0)
    video_starts: Optional[int] = Field(default=None, ge=0)
    spend_usd: float = Field(ge=0)
    ad_id: str = Field(min_length=1)


class OutcomeReport(StrictModel):
    """Row from outcome_reports.sqlite (table: outcome_reports)."""

    report_id: str = Field(min_length=1)
    delivery_id: str = Field(min_length=1)
    event: str = Field(min_length=1)
    stage: Literal["funnel", "outcome"]
    count: Optional[int] = Field(default=None, ge=0)
    reported_on: date
    settles_on: Optional[date] = None
    measurement_definition: Optional[str] = None

    @field_validator("measurement_definition", "settles_on", mode="before")
    @classmethod
    def _normalize_optional_fields(cls, value: object) -> object:
        return _empty_str_to_none(value)

    @model_validator(mode="after")
    def _validate_settlement_invariant(self) -> OutcomeReport:
        if self.settles_on is not None:
            if self.count is not None or self.settles_on < self.reported_on:
                raise ValueError(
                    f"OutcomeReport {self.report_id} violates settles_on invariant"
                )
        return self


class SecondaryReport(StrictModel):
    """Row from secondary_reports.sqlite (table: secondary_reports)."""

    report_id: str = Field(min_length=1)
    delivery_id: str = Field(min_length=1)
    metric: str = Field(min_length=1)
    numerator: Optional[int] = Field(default=None, ge=0)
    denominator: Optional[int] = Field(default=None, ge=0)
    window_days: int = Field(ge=0)
    reported_on: date
    settles_on: Optional[date] = None

    @field_validator("settles_on", mode="before")
    @classmethod
    def _normalize_settles_on(cls, value: object) -> object:
        return _empty_str_to_none(value)

    @model_validator(mode="after")
    def _validate_ratio_and_settlement(self) -> SecondaryReport:
        if self.numerator is not None:
            if self.denominator is None or self.numerator > self.denominator:
                raise ValueError(
                    f"SecondaryReport {self.report_id} violates numerator/denominator bounds"
                )
        if self.settles_on is not None:
            if self.numerator is not None or self.settles_on < self.reported_on:
                raise ValueError(
                    f"SecondaryReport {self.report_id} violates settles_on invariant"
                )
        return self


class AdLimit(StrictModel):
    """Row from ad_limits.sqlite (table: ad_limits)."""

    limit_id: str = Field(min_length=1)
    scope_id: str = Field(min_length=1)
    ad_id: str = Field(min_length=1)
    max_spend_usd: Optional[float] = Field(default=None, ge=0)
    remaining_capacity: Optional[int] = Field(default=None, ge=0)
    effective_on: date
    reported_on: date
    reason: str = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_at_least_one_limit(self) -> AdLimit:
        if self.max_spend_usd is None and self.remaining_capacity is None:
            raise ValueError(
                f"AdLimit {self.limit_id} must define max_spend_usd or remaining_capacity"
            )
        return self


class ABTestRecord(StrictModel):
    """Row from ab_tests.sqlite (table: ab_tests)."""

    comparison_id: str = Field(min_length=1)
    arm_id: str = Field(min_length=1)
    delivery_id: str = Field(min_length=1)
    assignment_method: str = Field(min_length=1)
    changed_element: str = Field(min_length=1)
    held_fixed: str = Field(min_length=1)
    reported_on: date


class VideoSegmentMetric(StrictModel):
    """Row from video_segment_metrics.sqlite (table: video_segment_metrics)."""

    segment_report_id: str = Field(min_length=1)
    delivery_id: str = Field(min_length=1)
    segment_start_ms: int = Field(ge=0)
    segment_end_ms: int = Field(gt=0)
    playbacks_at_start: int = Field(ge=0)
    playbacks_at_end: int = Field(ge=0)
    cta_clicks: Optional[int] = Field(default=None, ge=0)
    reported_on: date

    @model_validator(mode="after")
    def _validate_segment_bounds(self) -> VideoSegmentMetric:
        if self.segment_end_ms <= self.segment_start_ms:
            raise ValueError(
                f"VideoSegmentMetric {self.segment_report_id}: segment_end_ms <= segment_start_ms"
            )
        if self.playbacks_at_end > self.playbacks_at_start:
            raise ValueError(
                f"VideoSegmentMetric {self.segment_report_id}: playbacks_at_end > playbacks_at_start"
            )
        return self
