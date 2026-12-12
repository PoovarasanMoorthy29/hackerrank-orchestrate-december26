"""Phase 5: Hybrid deterministic + optional LLM rule extraction from requests and ad_limits."""

from __future__ import annotations

import re
from datetime import date
from typing import Literal, Optional, Protocol

from pydantic import Field

from .allocator import (
    AllocationOptions,
    ReservationBlockSpec,
    TestSpec,
    _parse_question_directives,
)
from .data_store import DataStore
from .models import MarketingRequest, StrictModel
from .temporal import (
    ResolvedAdLimits,
    TemporalCaseSnapshot,
    build_temporal_case_snapshot,
)

_MONTHS: dict[str, int] = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
}

_NUMBER_WORDS: dict[str, int] = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}

_ISO_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
_MONTH_DAY_RE = re.compile(
    r"\b(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{1,2})\b",
    re.IGNORECASE,
)

# Test pricing patterns
_PER_ARM_MEDIA_RE = re.compile(
    r"(?:at least\s+|agreed media floor is\s+|media is\s+)?\$([0-9]+(?:\.[0-9]+)?)"
    r"(?:\s+of\s+media)?\s+(?:per\s+arm|for\s+each\s+arm|-per-arm)",
    re.IGNORECASE,
)
_SETUP_FEE_RE = re.compile(
    r"(?:setup(?:\s+fee)?|readout setup)\s+(?:is\s+)?\$([0-9]+(?:\.[0-9]+)?)|"
    r"one-time\s+\$([0-9]+(?:\.[0-9]+)?)\s+setup\s+fee",
    re.IGNORECASE,
)
_NO_SETUP_RE = re.compile(r"\bno setup charge\b", re.IGNORECASE)

# Named test slots (e.g. Standard vs Accelerated in ad-limit_701)
_NAMED_SLOT_RE = re.compile(
    r"\b(Standard|Accelerated)\s+costs\s+\$([0-9]+(?:\.[0-9]+)?)\s+total,\s+"
    r"needs\s+(\d+)\s+(?:assigned\s+users\s+)?per\s+arm,\s+"
    r"(?:has\s+(\d+)\s+available\s+per\s+arm\s+in\s+total,\s+and\s+(?:can\s+)?delivers?\s+(\d+)\s+per\s+arm\s+per\s+day|"
    r"can\s+deliver\s+(\d+)\s+per\s+arm\s+per\s+day,\s+and\s+has\s+(\d+)\s+(?:approved\s+unique\s+users\s+)?per\s+arm\s+in\s+total)",
    re.IGNORECASE,
)

# Single-slot timing & capacity patterns (e.g. ad-limit_10, ad-limit_22)
_TEST_SLOT_START_RE = re.compile(
    r"(?:test slot is|Start|begins)\s+("
    r"\d{4}-\d{2}-\d{2}|"
    r"(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2})",
    re.IGNORECASE,
)
_DEADLINE_DATE_RE = re.compile(
    r"(?:if\s+the\s+|by\s+the\s+)("
    r"(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2}|\d{4}-\d{2}-\d{2})"
    r"\s+(?:result\s+deadline|readout)",
    re.IGNORECASE,
)
_RECIPIENTS_PER_ARM_RE = re.compile(
    r"(?:each\s+arm\s+must\s+book\s+(\d+)\s+(?:distinct\s+|unique\s+)?(?:eligible\s+)?(?:recipients|people|users)|"
    r"(?:book|takes|needs)\s+(\d+)\s+(?:distinct\s+|unique\s+)?(?:eligible\s+)?(?:recipients|people|users)\s+per\s+arm)",
    re.IGNORECASE,
)
_TOTAL_AVAIL_PER_ARM_RE = re.compile(
    r"with\s+(\d+)\s+available\s+per\s+arm", re.IGNORECASE
)
_DAILY_CAP_PER_ARM_RE = re.compile(
    r"(?:and\s+|room\s+to\s+assign\s+)(\d+)\s+(?:assigned\s+)?per\s+arm\s+(?:per|each)\s+day",
    re.IGNORECASE,
)
_REVIEW_DAYS_RE = re.compile(
    r"allow\s+(two|three|four|five|six|seven|eight|nine|ten|\d+)\s+(?:more\s+)?days?\s+after\s+delivery",
    re.IGNORECASE,
)

# Creative & reservation patterns
_RESERVATION_PRICE_RE = re.compile(
    r"(?:Signed indivisible booking[^$]*\$|full\s+\$)([0-9]+(?:\.[0-9]+)?)",
    re.IGNORECASE,
)
_CREATIVE_RESTRICTION_RE = re.compile(
    r"(artwork must|must\s+(?:visibly|explicitly)\s+show|must\s+introduce|requires\s+(?:a|the)|"
    r"is\s+excluded|cannot\s+(?:fill|be\s+used|substitute)|not\s+approved|"
    r"caption-only\s+placement|send\s+no\s+attached|names\s+the\s+other\s+market|"
    r"only\s+cleared\s+render|cleared\s+for\s+the|match\s+the\s+visible|check\s+the\s+media|"
    r"top\s+\d+%\s+of\s+its\s+height|played\s+portion|"
    r"telugu\s+body\s+copy|english\s+body\s+copy|insufficient)",
    re.IGNORECASE,
)
_REQUIRES_VISUAL_RE = re.compile(
    r"(artwork|image|photo|still|video|footage|frame|render|wrapper|title\s+card|"
    r"screen|cropped|height|cup|finish|upper|swoosh|opening\s+shot|opening\s+second|"
    r"visible|media\s+as\s+served)",
    re.IGNORECASE,
)
_REQUIRES_COPY_RE = re.compile(
    r"(caption|copy|headline|cta|button|body\s+copy|label|parlour|edition\s+name)",
    re.IGNORECASE,
)


class NamedTestSpec(StrictModel):
    """Test pricing/timing specification tagged with slot name and source_id."""

    __test__ = False

    name: str
    source_id: str
    spec: TestSpec
    extraction_method: Literal["deterministic", "llm"] = "deterministic"


class CreativeRestriction(StrictModel):
    """Detected creative, copy, CTA, language, or visual slot requirement."""

    source_id: str
    scope_id: Optional[str] = None
    ad_id: Optional[str] = None
    requirement_text: str
    requires_visual_check: bool = False
    requires_copy_check: bool = False
    blocks_ad_by_limit: bool = False


class UnresolvedRulePayload(StrictModel):
    """Structured schema for optional LLM rule-extraction fallback."""

    per_ad_outcome_values: dict[str, float] = Field(default_factory=dict)
    incentive_already_netted: Optional[bool] = None
    reservation_mode: Optional[bool] = None
    reservation_prices: dict[str, float] = Field(default_factory=dict)
    per_arm_media_usd: Optional[float] = None
    setup_fee_usd: Optional[float] = None
    blocked_ads: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class LLMRuleFallbackClient(Protocol):
    """Protocol for an optional LLM fallback invoked only when deterministic parsing is insufficient."""

    def extract_rules(
        self,
        request: MarketingRequest,
        active_limit_reasons: dict[tuple[str, str], tuple[str, str]],
    ) -> UnresolvedRulePayload:
        ...


class ExtractedRules(StrictModel):
    """Complete structured rules extracted for a single marketing request at as_of."""

    case_id: str
    per_ad_outcome_values: dict[str, float] = Field(default_factory=dict)
    limit_contributions: dict[tuple[str, str], float] = Field(default_factory=dict)
    incentive_already_netted: bool = False
    rank_net_value_per_dollar: bool = False
    reservation_mode: bool = False
    require_positive_net_value: bool = False
    reservation_blocks: dict[tuple[str, str], ReservationBlockSpec] = Field(
        default_factory=dict
    )
    test_specs: tuple[NamedTestSpec, ...] = ()
    creative_restrictions: tuple[CreativeRestriction, ...] = ()
    blocked_ads: frozenset[str] = frozenset()
    blocked_scope_ads: frozenset[tuple[str, str]] = frozenset()
    used_llm_fallback: bool = False
    unresolved_signals: tuple[str, ...] = ()

    def to_allocation_options(
        self,
        extra_blocked_scope_ads: Optional[set[tuple[str, str]]] = None,
        extra_blocked_ads: Optional[set[str]] = None,
        selected_test_spec: Optional[TestSpec] = None,
    ) -> AllocationOptions:
        """Convert extracted rules into AllocationOptions for Phase 4 allocate_case()."""
        blocked_sa = set(self.blocked_scope_ads)
        if extra_blocked_scope_ads:
            blocked_sa.update(extra_blocked_scope_ads)

        blocked_a = set(self.blocked_ads)
        if extra_blocked_ads:
            blocked_a.update(extra_blocked_ads)

        chosen_test = selected_test_spec
        if chosen_test is None and len(self.test_specs) == 1:
            chosen_test = self.test_specs[0].spec

        return AllocationOptions(
            per_ad_outcome_values=dict(self.per_ad_outcome_values),
            incentive_already_netted=self.incentive_already_netted,
            rank_net_value_per_dollar=self.rank_net_value_per_dollar,
            reservation_mode=self.reservation_mode,
            require_positive_net_value=self.require_positive_net_value,
            reservation_blocks=dict(self.reservation_blocks),
            blocked_scope_ads=blocked_sa,
            blocked_ads=blocked_a,
            test_spec=chosen_test,
        )


def _parse_date_token(token: str, reference_date: date) -> Optional[date]:
    token_clean = token.strip()
    if _ISO_DATE_RE.fullmatch(token_clean):
        return date.fromisoformat(token_clean)
    m = _MONTH_DAY_RE.fullmatch(token_clean)
    if m:
        month = _MONTHS[m.group(1).lower()]
        day = int(m.group(2))
        year = reference_date.year
        # Handle December -> January boundary cleanly
        if reference_date.month == 12 and month == 1:
            year += 1
        return date(year, month, day)
    return None


def _parse_review_days(text: str) -> int:
    m = _REVIEW_DAYS_RE.search(text)
    if not m:
        return 0
    raw = m.group(1).lower()
    if raw.isdigit():
        return int(raw)
    return _NUMBER_WORDS.get(raw, 0)


def _extract_test_specs_from_text(
    text: str,
    source_id: str,
    reference_date: date,
    deadline_override: Optional[date] = None,
) -> list[NamedTestSpec]:
    """Deterministically parse single or named multi-slot test specs from text."""
    specs: list[NamedTestSpec] = []

    start_date: Optional[date] = None
    m_start = _TEST_SLOT_START_RE.search(text)
    if m_start:
        start_date = _parse_date_token(m_start.group(1), reference_date)

    review_days = _parse_review_days(text)
    result_needed_by = deadline_override
    m_dead = _DEADLINE_DATE_RE.search(text)
    if m_dead:
        parsed_dead = _parse_date_token(m_dead.group(1), reference_date)
        if parsed_dead is not None:
            result_needed_by = parsed_dead

    named_matches = list(_NAMED_SLOT_RE.finditer(text))
    if named_matches:
        for nm in named_matches:
            slot_name = nm.group(1).capitalize()
            total_cost = float(nm.group(2))
            req_per_arm = int(nm.group(3))
            if nm.group(4) is not None and nm.group(5) is not None:
                avail_per_arm = int(nm.group(4))
                daily_cap = int(nm.group(5))
            else:
                daily_cap = int(nm.group(6))
                avail_per_arm = int(nm.group(7))
            specs.append(
                NamedTestSpec(
                    name=slot_name,
                    source_id=source_id,
                    spec=TestSpec(
                        total_cost_override_usd=total_cost,
                        start_date=start_date,
                        recipients_per_arm=req_per_arm,
                        total_available_per_arm=avail_per_arm,
                        daily_capacity_per_arm=daily_cap,
                        review_days=review_days,
                        result_needed_by=result_needed_by,
                    ),
                )
            )
        return specs

    m_media = _PER_ARM_MEDIA_RE.search(text)
    if m_media:
        per_arm_media = float(m_media.group(1))
        setup_fee = 0.0
        if not _NO_SETUP_RE.search(text):
            m_setup = _SETUP_FEE_RE.search(text)
            if m_setup:
                fee_str = m_setup.group(1) or m_setup.group(2)
                if fee_str:
                    setup_fee = float(fee_str)

        m_rec = _RECIPIENTS_PER_ARM_RE.search(text)
        m_avail = _TOTAL_AVAIL_PER_ARM_RE.search(text)
        m_daily = _DAILY_CAP_PER_ARM_RE.search(text)
        rec_count = (m_rec.group(1) or m_rec.group(2)) if m_rec else None

        specs.append(
            NamedTestSpec(
                name="default",
                source_id=source_id,
                spec=TestSpec(
                    per_arm_media_usd=per_arm_media,
                    num_arms=2,
                    setup_fee_usd=setup_fee,
                    start_date=start_date,
                    recipients_per_arm=int(rec_count) if rec_count else None,
                    total_available_per_arm=int(m_avail.group(1)) if m_avail else None,
                    daily_capacity_per_arm=int(m_daily.group(1)) if m_daily else None,
                    review_days=review_days,
                    result_needed_by=result_needed_by,
                ),
            )
        )

    return specs


def extract_case_rules(
    store: DataStore,
    case_id: str,
    snapshot: Optional[TemporalCaseSnapshot] = None,
    llm_fallback: Optional[LLMRuleFallbackClient] = None,
) -> ExtractedRules:
    """Extract economic, reservation, test, and creative rules for case_id using regex first."""
    request = store.get_request_by_case_id(case_id)
    if request is None:
        raise KeyError(f"Unknown case_id: {case_id!r}")

    snap = snapshot or build_temporal_case_snapshot(store, case_id)

    (
        per_ad_values,
        rank_per_dollar,
        reservation_mode,
        require_pos_nv,
        incentive_netted,
        limit_contribs,
    ) = _parse_question_directives(request, snap.ad_limits_by_key)

    reservation_blocks: dict[tuple[str, str], ReservationBlockSpec] = {}
    creative_restrictions: list[CreativeRestriction] = []
    blocked_scope_ads: set[tuple[str, str]] = set()
    test_specs: list[NamedTestSpec] = []
    seen_test_texts: set[str] = set()

    # Check question-level test deadlines & specs
    question_deadline: Optional[date] = None
    m_q_dead = _DEADLINE_DATE_RE.search(request.question)
    if m_q_dead:
        question_deadline = _parse_date_token(m_q_dead.group(1), request.as_of)

    q_tests = _extract_test_specs_from_text(
        request.question,
        source_id=request.case_id,
        reference_date=request.as_of,
        deadline_override=question_deadline,
    )
    if q_tests:
        test_specs.extend(q_tests)
        seen_test_texts.add(request.question)

    if _CREATIVE_RESTRICTION_RE.search(request.question):
        creative_restrictions.append(
            CreativeRestriction(
                source_id=request.case_id,
                requirement_text=request.question,
                requires_visual_check=bool(_REQUIRES_VISUAL_RE.search(request.question)),
                requires_copy_check=bool(_REQUIRES_COPY_RE.search(request.question)),
                blocks_ad_by_limit=False,
            )
        )

    active_reasons_for_llm: dict[tuple[str, str], tuple[str, str]] = {}

    for (scope_id, ad_id), lim_bundle in sorted(snap.ad_limits_by_key.items()):
        active = lim_bundle.active_limit
        if active is None:
            continue

        is_zero_blocked = (
            (active.max_spend_usd is not None and active.max_spend_usd <= 0)
            or active.remaining_capacity == 0
        )
        if is_zero_blocked:
            blocked_scope_ads.add((scope_id, ad_id))

        reason = active.reason
        active_reasons_for_llm[(scope_id, ad_id)] = (active.limit_id, reason)

        # Reservation block price extraction
        m_res = _RESERVATION_PRICE_RE.search(reason)
        if m_res or reservation_mode:
            price = (
                float(m_res.group(1))
                if m_res
                else (float(active.max_spend_usd) if active.max_spend_usd is not None else 0.0)
            )
            if price > 0:
                unit_c = per_ad_values.get(
                    ad_id,
                    limit_contribs.get((scope_id, ad_id), request.outcome_value_usd),
                )
                reservation_blocks[(scope_id, ad_id)] = ReservationBlockSpec(
                    scope_id=scope_id,
                    ad_id=ad_id,
                    price_usd=price,
                    unit_contribution_usd=unit_c,
                    incentive_already_netted=incentive_netted,
                )

        # Test cost/timing extraction from active ad_limits.reason
        if reason not in seen_test_texts:
            lim_tests = _extract_test_specs_from_text(
                reason,
                source_id=active.limit_id,
                reference_date=request.as_of,
                deadline_override=question_deadline,
            )
            if lim_tests:
                test_specs.extend(lim_tests)
                seen_test_texts.add(reason)

        # Creative restrictions in active ad_limits.reason
        if _CREATIVE_RESTRICTION_RE.search(reason) or is_zero_blocked:
            creative_restrictions.append(
                CreativeRestriction(
                    source_id=active.limit_id,
                    scope_id=scope_id,
                    ad_id=ad_id,
                    requirement_text=reason,
                    requires_visual_check=bool(_REQUIRES_VISUAL_RE.search(reason)),
                    requires_copy_check=bool(_REQUIRES_COPY_RE.search(reason)),
                    blocks_ad_by_limit=is_zero_blocked,
                )
            )

    # Identify unresolved signals where deterministic regex could not extract an expected rule
    unresolved: list[str] = []
    if (
        request.objective == "net_value"
        and request.outcome_value_usd is None
        and not per_ad_values
        and not limit_contribs
    ):
        unresolved.append("missing_net_value_contribution_terms")

    if (
        re.search(
            r"\b(media floor|setup fee|per arm|per-arm|by the .* readout)\b",
            request.question,
            re.IGNORECASE,
        )
        and not test_specs
    ):
        unresolved.append("unparsed_test_cost_or_schedule")

    used_llm = False
    blocked_ads: set[str] = set()
    if unresolved and llm_fallback is not None:
        payload = llm_fallback.extract_rules(request, active_reasons_for_llm)
        used_llm = True
        for ad_id, val in payload.per_ad_outcome_values.items():
            per_ad_values.setdefault(ad_id, val)
        if payload.incentive_already_netted is not None and not incentive_netted:
            incentive_netted = payload.incentive_already_netted
        if payload.reservation_mode is not None and not reservation_mode:
            reservation_mode = payload.reservation_mode
        if payload.per_arm_media_usd is not None and not test_specs:
            test_specs.append(
                NamedTestSpec(
                    name="llm_extracted",
                    source_id=request.case_id,
                    spec=TestSpec(
                        per_arm_media_usd=payload.per_arm_media_usd,
                        setup_fee_usd=payload.setup_fee_usd or 0.0,
                        result_needed_by=question_deadline,
                    ),
                    extraction_method="llm",
                )
            )
        blocked_ads.update(payload.blocked_ads)

    return ExtractedRules(
        case_id=case_id,
        per_ad_outcome_values=per_ad_values,
        limit_contributions=limit_contribs,
        incentive_already_netted=incentive_netted,
        rank_net_value_per_dollar=rank_per_dollar,
        reservation_mode=reservation_mode,
        require_positive_net_value=require_pos_nv,
        reservation_blocks=reservation_blocks,
        test_specs=tuple(test_specs),
        creative_restrictions=tuple(creative_restrictions),
        blocked_ads=frozenset(blocked_ads),
        blocked_scope_ads=frozenset(blocked_scope_ads),
        used_llm_fallback=used_llm,
        unresolved_signals=tuple(unresolved),
    )
