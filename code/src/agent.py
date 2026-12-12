"""Phase 6: Grounded campaign planning agent orchestrating Phases 1-5 with Google Gemini (google-genai)."""

from __future__ import annotations

import json
import os
import random
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable, Literal, Optional, Protocol, TypeVar

from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from pydantic import BaseModel

try:
    import httpx2 as _httpx2

    _NETWORK_TRANSIENT_ERRORS: tuple[type[BaseException], ...] = (
        TimeoutError,
        ConnectionError,
        OSError,
        _httpx2.TransportError,
    )
except ImportError:  # pragma: no cover
    _NETWORK_TRANSIENT_ERRORS = (TimeoutError, ConnectionError, OSError)

from .allocator import (
    AllocationPlan,
    TestFeasibilityResult,
    allocate_case,
    evaluate_test_feasibility,
)
from .config import ProjectConfig, get_config
from .data_store import DataStore
from .media_inspector import (
    MediaInspectionReport,
    MediaInspector,
    VisionBackend,
    VisionInspectionOutput,
)
from .metrics_engine import CaseMetricsBundle, compute_case_metrics
from .models import Ad, MarketingRequest, StrictModel
from .rule_extractor import (
    ExtractedRules,
    LLMRuleFallbackClient,
    UnresolvedRulePayload,
    extract_case_rules,
)
from .telemetry import TelemetryTracker
from .temporal import (
    TemporalCaseSnapshot,
    build_temporal_case_snapshot,
    filter_outcome_reports_as_of,
    filter_secondary_reports_as_of,
)
from .validator import (
    OutputRowModel,
    ValidationResult,
    collect_allowed_source_ids,
    validate_case_output,
)

TResp = TypeVar("TResp")
TSchema = TypeVar("TSchema", bound=BaseModel)

_PEER_MENTION_RE = re.compile(
    r"\b(peer|peers|competitor|competitors|benchmark|similar compan(?:y|ies))\b",
    re.IGNORECASE,
)
_ARCHIVE_MENTION_RE = re.compile(
    r"\b(archive|ineligible|other market|overseas|historic|historical|wrong audience|city name alone)\b",
    re.IGNORECASE,
)
_CAPTION_ONLY_RE = re.compile(
    r"(caption-only placement|send no attached image or video)", re.IGNORECASE
)


# --- Pydantic-compatible response schemas for Gemini Structured JSON Output ---


class _ComplianceCheckSchema(BaseModel):
    rule_text: str
    compliant: Optional[bool] = None
    reason: str


class _VisionSchema(BaseModel):
    visual_summary: str
    detected_elements: list[str]
    compliance_checks: list[_ComplianceCheckSchema]
    suggested_improvements: list[str]


class _RuleValueEntry(BaseModel):
    ad_id: str
    value_usd: float


class _RuleFallbackSchema(BaseModel):
    per_ad_outcome_values: list[_RuleValueEntry]
    incentive_already_netted: Optional[bool] = None
    reservation_mode: Optional[bool] = None
    per_arm_media_usd: Optional[float] = None
    setup_fee_usd: Optional[float] = None
    blocked_ads: list[str]
    notes: list[str]


class SynthesizedCreativeRec(BaseModel):
    ad_variant_id: Optional[str] = None
    element: str
    proposed_change: str
    reference: Optional[str] = None
    reason: Optional[str] = None
    source_id: Optional[str] = None


class SynthesizedComparison(BaseModel):
    status: Literal["analyzed", "proposed"]
    comparison_id: Optional[str] = None
    arms: list[str]
    varied: list[str]
    held_fixed: list[str]
    finding: Optional[str] = None
    decision_rule: Optional[str] = None
    estimated_cost_usd: Optional[float] = None
    available_for_test_usd: Optional[float] = None
    fits_budget: Optional[bool] = None
    fits_deadline: Optional[bool] = None


class SynthesizedEvidenceRef(BaseModel):
    source_id: str
    detail: str


class SynthesisOutput(BaseModel):
    creative_recommendations: list[SynthesizedCreativeRec]
    comparisons: list[SynthesizedComparison]
    evidence_refs: list[SynthesizedEvidenceRef]
    rationale: str


class SynthesisBackend(Protocol):
    """Protocol for LLM synthesis and targeted repair."""

    def synthesize(
        self,
        case_id: str,
        evidence_packet: dict[str, Any],
        is_complex: bool = False,
    ) -> SynthesisOutput:
        ...

    def repair(
        self,
        case_id: str,
        evidence_packet: dict[str, Any],
        previous_output: SynthesisOutput,
        validation_errors: tuple[str, ...],
        is_complex: bool = False,
    ) -> SynthesisOutput:
        ...


class AgentCaseResult(StrictModel):
    """Complete result of running one case through CampaignAgent."""

    case_id: str
    output_row: OutputRowModel
    validation: ValidationResult
    repair_attempts: int = 0
    trace_path: Optional[Path] = None


# --- Retry wrapper & Gemini SDK Helpers ---


_COOLDOWN_LOCK = threading.Lock()
_COOLDOWN_UNTIL = 0.0
_RETRY_AFTER_RE = re.compile(
    r"(?:Please retry in\s+|'retryDelay':\s*'|\x22retryDelay\x22:\s*\x22)(\d+(?:\.\d+)?)s",
    re.IGNORECASE,
)

GeminiErrorKind = Literal[
    "daily_quota",
    "rate_limit",
    "auth_error",
    "network_timeout",
    "server_error",
    "client_error",
    "unknown",
]


class GeminiAuthenticationError(genai_errors.APIError):
    """Non-retryable Gemini API authentication or permission error (401/403/invalid key)."""


class GeminiDailyQuotaError(genai_errors.APIError):
    """Non-retryable Gemini daily quota exhaustion error (e.g. Free Tier RPD limit)."""


class GeminiRateLimitError(genai_errors.APIError):
    """Gemini rate limit error after retries exhausted or excessive retry delay."""


class GeminiNetworkTimeoutError(TimeoutError):
    """Network or HTTP timeout error after retry attempts exhausted."""


def _wrap_api_error(
    cls: type[genai_errors.APIError], exc: genai_errors.APIError
) -> genai_errors.APIError:
    return cls(
        getattr(exc, "code", 0) or 0,
        getattr(exc, "details", None) or {"message": str(exc)},
        getattr(exc, "response", None),
    )


def _extract_retry_delay_sec(exc: Exception) -> Optional[float]:
    m = _RETRY_AFTER_RE.search(str(exc))
    if not m:
        return None
    try:
        return float(m.group(1))
    except ValueError:
        return None


def _is_daily_quota_message(msg: str) -> bool:
    markers = (
        "requestsperday",
        "perday",
        "per_day",
        "generate_requests_per_model_per_day",
        "daily limit",
        "daily quota",
        "rpd",
    )
    if any(marker in msg for marker in markers):
        return True
    return "free_tier_requests" in msg and ("day" in msg or "limit: 0" in msg)


def classify_gemini_error(
    exc: Exception,
    max_server_retry_delay_sec: float = 120.0,
) -> tuple[GeminiErrorKind, Optional[float]]:
    """Classify an exception into a clear Gemini failure category and optional retry delay."""
    if isinstance(exc, GeminiAuthenticationError):
        return "auth_error", None
    if isinstance(exc, GeminiDailyQuotaError):
        return "daily_quota", _extract_retry_delay_sec(exc)
    if isinstance(exc, GeminiNetworkTimeoutError):
        return "network_timeout", None

    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        msg = str(exc).lower()
        server_delay = _extract_retry_delay_sec(exc)

        if (
            code in (401, 403)
            or "api key not valid" in msg
            or "api_key_invalid" in msg
            or "unauthenticated" in msg
            or "permission_denied" in msg
            or "permission denied" in msg
        ):
            return "auth_error", None

        if _is_daily_quota_message(msg):
            return "daily_quota", server_delay

        if code == 429 or "rate" in msg or "resource_exhausted" in msg or "quota" in msg:
            if server_delay is not None and server_delay > max_server_retry_delay_sec:
                return "daily_quota", server_delay
            return "rate_limit", server_delay

        if code in (408, 504) or "timeout" in msg or "timed out" in msg:
            return "network_timeout", server_delay

        if code in (500, 502, 503, 529) or "unavailable" in msg or "overloaded" in msg:
            return "server_error", server_delay

        if code is not None and 400 <= int(code) < 500:
            return "client_error", None

        return "unknown", server_delay

    if isinstance(exc, _NETWORK_TRANSIENT_ERRORS):
        return "network_timeout", None

    return "unknown", None


def _call_with_retry(
    fn: Callable[[], TResp],
    max_attempts: int = 7,
    base_delay_sec: float = 1.5,
    max_server_retry_delay_sec: float = 120.0,
    max_backoff_sec: float = 90.0,
) -> TResp:
    """Execute a Gemini API call with bounded exponential backoff and fast-fail on fatal errors."""
    global _COOLDOWN_UNTIL
    last_exc: Optional[Exception] = None
    last_kind: GeminiErrorKind = "unknown"

    for attempt in range(1, max_attempts + 1):
        with _COOLDOWN_LOCK:
            cooldown_wait = _COOLDOWN_UNTIL - time.monotonic()
        if cooldown_wait > 0:
            bounded_cooldown = min(cooldown_wait, max_backoff_sec)
            time.sleep(bounded_cooldown + random.uniform(0.2, 1.0))

        try:
            return fn()
        except genai_errors.APIError as exc:
            kind, server_delay = classify_gemini_error(
                exc, max_server_retry_delay_sec=max_server_retry_delay_sec
            )
            if kind == "auth_error":
                raise _wrap_api_error(GeminiAuthenticationError, exc) from exc
            if kind == "daily_quota":
                raise _wrap_api_error(GeminiDailyQuotaError, exc) from exc
            if kind == "client_error" or kind == "unknown":
                raise
            last_exc = exc
            last_kind = kind
        except _NETWORK_TRANSIENT_ERRORS as exc:
            last_exc = exc
            last_kind = "network_timeout"
            server_delay = None

        if attempt == max_attempts:
            break

        exp_delay = min(
            max_backoff_sec,
            base_delay_sec * (2 ** (attempt - 1)) + random.uniform(0.0, 0.5),
        )
        if server_delay is not None:
            bounded_delay = min(max(server_delay, 1.0), max_backoff_sec)
            sleep_sec = min(max_backoff_sec, max(exp_delay, bounded_delay + random.uniform(0.5, 2.0)))
            with _COOLDOWN_LOCK:
                _COOLDOWN_UNTIL = max(_COOLDOWN_UNTIL, time.monotonic() + sleep_sec)
        else:
            sleep_sec = exp_delay
        time.sleep(sleep_sec)

    assert last_exc is not None
    if last_kind == "rate_limit" and isinstance(last_exc, genai_errors.APIError):
        raise _wrap_api_error(GeminiRateLimitError, last_exc) from last_exc
    if last_kind == "network_timeout" and not isinstance(last_exc, genai_errors.APIError):
        raise GeminiNetworkTimeoutError(
            f"Network/timeout error after {max_attempts} attempts: {last_exc}"
        ) from last_exc
    raise last_exc


def _extract_usage_tokens(response: Any) -> tuple[int, int, int]:
    """Extract (input_tokens, cached_input_tokens, output_tokens) from Gemini usage_metadata."""
    um = getattr(response, "usage_metadata", None)
    if um is None:
        return 0, 0, 0
    in_tok = int(getattr(um, "prompt_token_count", 0) or 0)
    cached_tok = int(getattr(um, "cached_content_token_count", 0) or 0)
    cand_tok = int(getattr(um, "candidates_token_count", 0) or 0)
    thought_tok = int(getattr(um, "thoughts_token_count", 0) or 0)
    return in_tok, cached_tok, cand_tok + thought_tok


def _parse_structured_response(response: Any, schema_cls: type[TSchema]) -> TSchema:
    """Parse structured JSON response from google-genai into schema_cls."""
    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, schema_cls):
        return parsed
    if isinstance(parsed, dict):
        return schema_cls.model_validate(parsed)
    text = getattr(response, "text", None)
    if text:
        return schema_cls.model_validate_json(text)
    raise RuntimeError(f"Gemini returned empty structured response for {schema_cls.__name__}")


def _mime_type_for_image(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in (".jpg", ".jpeg"):
        return "image/jpeg"
    if suffix == ".png":
        return "image/png"
    if suffix == ".webp":
        return "image/webp"
    return "image/jpeg"


class GeminiRuleFallbackClient:
    """Google Gen AI (google-genai) structured output adapter for LLMRuleFallbackClient."""

    def __init__(
        self,
        client: genai.Client,
        model: str,
        telemetry: TelemetryTracker,
    ) -> None:
        self._client = client
        self._model = model
        self._telemetry = telemetry

    def extract_rules(
        self,
        request: MarketingRequest,
        active_limit_reasons: dict[tuple[str, str], tuple[str, str]],
    ) -> UnresolvedRulePayload:
        user_payload = {
            "case_id": request.case_id,
            "objective": request.objective,
            "question": request.question,
            "active_limit_reasons": [
                {"scope_id": sid, "ad_id": aid, "limit_id": lid, "reason": rsn}
                for (sid, aid), (lid, rsn) in sorted(active_limit_reasons.items())
            ],
        }
        system_instruction = (
            "Extract ONLY explicitly stated numeric contribution values, "
            "incentive netting flags, reservation modes, test media/setup fees, "
            "or explicitly blocked ad IDs. Never invent or infer unstated numbers."
        )
        t0 = time.perf_counter()

        def _invoke() -> Any:
            return self._client.models.generate_content(
                model=self._model,
                contents=json.dumps(user_payload),
                config=genai_types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.0,
                    response_mime_type="application/json",
                    response_schema=_RuleFallbackSchema,
                ),
            )

        resp = _call_with_retry(_invoke)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        in_tok, cached_tok, out_tok = _extract_usage_tokens(resp)
        self._telemetry.record_call(
            case_id=request.case_id,
            stage="rule_fallback",
            model=self._model,
            input_tokens=in_tok,
            cached_input_tokens=cached_tok,
            output_tokens=out_tok,
            latency_ms=latency_ms,
        )
        parsed = _parse_structured_response(resp, _RuleFallbackSchema)
        return UnresolvedRulePayload(
            per_ad_outcome_values={
                item.ad_id: item.value_usd for item in parsed.per_ad_outcome_values
            },
            incentive_already_netted=parsed.incentive_already_netted,
            reservation_mode=parsed.reservation_mode,
            per_arm_media_usd=parsed.per_arm_media_usd,
            setup_fee_usd=parsed.setup_fee_usd,
            blocked_ads=list(parsed.blocked_ads),
            notes=list(parsed.notes),
        )


class GeminiVisionBackend:
    """Google Gen AI (google-genai) multimodal vision adapter for MediaInspector."""

    def __init__(
        self,
        client: genai.Client,
        model: str,
        telemetry: TelemetryTracker,
    ) -> None:
        self._client = client
        self._model = model
        self._telemetry = telemetry
        self._thread_local = threading.local()

    def set_thread_case_id(self, case_id: str) -> None:
        self._thread_local.case_id = case_id

    def get_thread_case_id(self) -> str:
        return getattr(self._thread_local, "case_id", "unknown")

    def inspect_images(
        self,
        ad: Ad,
        image_paths: list[Path],
        prompt_context: str,
    ) -> VisionInspectionOutput:
        parts: list[Any] = [
            (
                f"Inspect creative assets for ad_id={ad.ad_id} (brand={ad.brand}).\n"
                f"Ad copy: {ad.ad_copy}\nCTA: {ad.cta}\n"
                f"Task & slot requirements:\n{prompt_context}\n"
                "Only mark compliant=false when the image clearly contradicts an explicit requirement. "
                "Use compliant=null when uncertain."
            )
        ]
        for img_path in image_paths[:8]:
            parts.append(
                genai_types.Part.from_bytes(
                    data=img_path.read_bytes(),
                    mime_type=_mime_type_for_image(img_path),
                )
            )

        system_instruction = (
            "You are a marketing creative compliance auditor. Describe only what "
            "is directly visible in the provided image(s)/frame(s). Never guess."
        )
        t0 = time.perf_counter()

        def _invoke() -> Any:
            return self._client.models.generate_content(
                model=self._model,
                contents=parts,
                config=genai_types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.0,
                    response_mime_type="application/json",
                    response_schema=_VisionSchema,
                ),
            )

        resp = _call_with_retry(_invoke)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        in_tok, cached_tok, out_tok = _extract_usage_tokens(resp)
        self._telemetry.record_call(
            case_id=self.get_thread_case_id(),
            stage="vision_inspect",
            model=self._model,
            input_tokens=in_tok,
            cached_input_tokens=cached_tok,
            output_tokens=out_tok,
            latency_ms=latency_ms,
        )
        parsed = _parse_structured_response(resp, _VisionSchema)
        compliance_map = {
            chk.rule_text: chk.compliant
            for chk in parsed.compliance_checks
            if chk.compliant is not None
        }
        return VisionInspectionOutput(
            visual_summary=parsed.visual_summary,
            detected_elements=tuple(parsed.detected_elements),
            compliance_matches=compliance_map,
            suggested_improvements=tuple(parsed.suggested_improvements),
        )


_SYNTHESIS_SYSTEM_PROMPT = """You are a senior marketing analytics strategist producing a strictly evidence-grounded campaign plan.

Rules you MUST follow:
1. Ground every claim strictly in the provided evidence_packet (filtered to reported_on <= as_of). Do NOT invent metrics, dates, counts, or source IDs.
2. `allocations`, `unallocated_budget_usd`, and `decision_metrics` are deterministically locked outside your output. Do not contradict them.
3. Populate `creative_recommendations` ONLY when the request asks for a creative edit/recommendation, a creative restriction applies, or video segment / A/B / peer evidence warrants an edit. Use exact timestamps (e.g., "00:03–00:04"), copy lines, or image details in `reference`, and cite a valid `source_id` from `allowed_source_ids`. Use `[]` when no creative recommendation is warranted.
4. Populate `comparisons`:
   - If `ab_comparisons` has visible completed tests, include one `"analyzed"` entry per `comparison_id` using its exact `comparison_id` and `arm_id`s, stating `varied`, `held_fixed`, and a precise `finding` (primary & secondary numbers, secondary limit check, and whether confounded if multiple elements varied).
   - If any arm in an A/B comparison has `pending` or `unavailable` primary or secondary metrics (or settles after `decision_deadline`), keep `status: "analyzed"`, report any confirmed historical numbers without fabricating missing values, explicitly mark the unsettled arm/comparison as pending/inconclusive with its settlement date, and NEVER claim a conclusive winner or causal lift.
   - If the question or evidence calls for a follow-up test, include a `"proposed"` entry with `comparison_id: null`, short `arms` labels, single `varied` element, `held_fixed` list, and `decision_rule`.
   - When `test_feasibilities` is non-empty, include `estimated_cost_usd`, `available_for_test_usd`, `fits_budget` (and `fits_deadline` if present) matching the locked feasibility values.
   - Use `[]` when no completed or proposed comparison applies.
5. Populate `evidence_refs` with `{"source_id": ..., "detail": ...}` using ONLY IDs listed in `allowed_source_ids`. Always cite the request `case_id` and (when `campaign_brief` is provided) `campaign_id`, plus the eligible `scope_id`s, key `delivery_id`s, `outcome-report_*`, `secondary-report_*`, `ad-limit_*`, `ab-test_*`, `video-segment_*`, and `ad_*` used in your decision.
6. Write a concise, accurate `rationale` (1–4 sentences) grounded in `evidence_packet` that explicitly states:
   - the exact allocation amount(s) in USD (or `$0` if none funded),
   - the exact unallocated budget in USD,
   - the primary metric name and value (or `pending`/`unavailable`/`projected` status),
   - the secondary metric result and constraint compliance (`<=`/`>=` limit), and
   - important evidence limitations (pending/unsettled metrics, post-deadline settlement, active spend caps, blocked creatives, or confounded A/B tests) plus any specific calculation requested in `question`."""


class GeminiSynthesisBackend:
    """Google Gen AI (google-genai) structured output adapter for SynthesisOutput and repair."""

    def __init__(
        self,
        client: genai.Client,
        default_model: str,
        complex_model: Optional[str],
        telemetry: TelemetryTracker,
    ) -> None:
        self._client = client
        self._default_model = default_model
        self._complex_model = complex_model or default_model
        self._telemetry = telemetry

    def _select_model(self, is_complex: bool) -> str:
        return self._complex_model if is_complex else self._default_model

    def synthesize(
        self,
        case_id: str,
        evidence_packet: dict[str, Any],
        is_complex: bool = False,
    ) -> SynthesisOutput:
        model = self._select_model(is_complex)
        payload_str = json.dumps(evidence_packet, ensure_ascii=False, default=str)
        t0 = time.perf_counter()

        def _invoke() -> Any:
            return self._client.models.generate_content(
                model=model,
                contents=payload_str,
                config=genai_types.GenerateContentConfig(
                    system_instruction=_SYNTHESIS_SYSTEM_PROMPT,
                    temperature=0.0,
                    response_mime_type="application/json",
                    response_schema=SynthesisOutput,
                ),
            )

        resp = _call_with_retry(_invoke)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        in_tok, cached_tok, out_tok = _extract_usage_tokens(resp)
        self._telemetry.record_call(
            case_id=case_id,
            stage="synthesize",
            model=model,
            input_tokens=in_tok,
            cached_input_tokens=cached_tok,
            output_tokens=out_tok,
            latency_ms=latency_ms,
        )
        return _parse_structured_response(resp, SynthesisOutput)

    def repair(
        self,
        case_id: str,
        evidence_packet: dict[str, Any],
        previous_output: SynthesisOutput,
        validation_errors: tuple[str, ...],
        is_complex: bool = False,
    ) -> SynthesisOutput:
        model = self._select_model(is_complex)
        repair_msg = {
            "validation_errors": list(validation_errors),
            "previous_output": previous_output.model_dump(),
            "evidence_packet": evidence_packet,
        }
        prompt_str = (
            "Fix ONLY the validation errors listed below while keeping all facts "
            "grounded in `evidence_packet` and using only `allowed_source_ids`:\n"
            + json.dumps(repair_msg, ensure_ascii=False, default=str)
        )
        t0 = time.perf_counter()

        def _invoke() -> Any:
            return self._client.models.generate_content(
                model=model,
                contents=prompt_str,
                config=genai_types.GenerateContentConfig(
                    system_instruction=_SYNTHESIS_SYSTEM_PROMPT,
                    temperature=0.0,
                    response_mime_type="application/json",
                    response_schema=SynthesisOutput,
                ),
            )

        resp = _call_with_retry(_invoke)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        in_tok, cached_tok, out_tok = _extract_usage_tokens(resp)
        self._telemetry.record_call(
            case_id=case_id,
            stage="repair",
            model=model,
            input_tokens=in_tok,
            cached_input_tokens=cached_tok,
            output_tokens=out_tok,
            latency_ms=latency_ms,
        )
        return _parse_structured_response(resp, SynthesisOutput)


# --- Helpers for Compliance Bridge, Peer Evidence, and Locked Output Assembly ---


def evaluate_creative_compliance(
    store: DataStore,
    rules: ExtractedRules,
    media_report: MediaInspectionReport,
) -> tuple[set[tuple[str, str]], list[str]]:
    """Bridge creative restrictions + media findings into explicit blocked (scope_id, ad_id) pairs.

    Safety: Never block an ad based on uncertain/None visual findings.
    """
    blocked: set[tuple[str, str]] = set()
    notes: list[str] = []
    insp_by_ad = {insp.ad_id: insp for insp in media_report.ads_inspected}

    for rest in rules.creative_restrictions:
        if rest.blocks_ad_by_limit or rest.scope_id is None or rest.ad_id is None:
            continue
        ad = store.get_ad(rest.ad_id)
        if ad is None:
            continue

        if _CAPTION_ONLY_RE.search(rest.requirement_text) and len(ad.media_paths) > 0:
            blocked.add((rest.scope_id, rest.ad_id))
            notes.append(
                f"Blocked ({rest.scope_id}, {rest.ad_id}) via {rest.source_id}: caption-only slot cannot use attached media."
            )
            continue

        insp = insp_by_ad.get(rest.ad_id)
        if insp is not None and insp.compliance_matches:
            for rule_key, is_compliant in insp.compliance_matches.items():
                if is_compliant is False and (
                    rest.source_id in rule_key
                    or rest.requirement_text[:30].lower() in rule_key.lower()
                    or len(insp.compliance_matches) == 1
                ):
                    blocked.add((rest.scope_id, rest.ad_id))
                    notes.append(
                        f"Blocked ({rest.scope_id}, {rest.ad_id}) via {rest.source_id}: failed visual check '{rule_key}'."
                    )
                    break

    return blocked, notes


def collect_peer_evidence(
    store: DataStore,
    request: MarketingRequest,
) -> tuple[list[dict[str, Any]], set[str]]:
    """Retrieve campaign-matched peer ads and their cutoff-filtered deliveries/reports."""
    if not _PEER_MENTION_RE.search(request.question):
        return [], set()

    peer_ads = [
        ad
        for ad in store.get_ads_by_campaign_id(request.campaign_id, include_peer=True)
        if ad.ad_source == "peer"
    ]
    peer_entries: list[dict[str, Any]] = []
    peer_source_ids: set[str] = set()

    for ad in peer_ads:
        peer_source_ids.add(ad.ad_id)
        deliveries_info: list[dict[str, Any]] = []
        for d in store.get_deliveries_by_ad_id(ad.ad_id):
            scope = store.get_scope(d.scope_id)
            if scope is not None:
                peer_source_ids.add(scope.scope_id)
            peer_source_ids.add(d.delivery_id)
            vis_out = filter_outcome_reports_as_of(
                store.get_outcome_reports_by_delivery_id(d.delivery_id), request.as_of
            )
            vis_sec = filter_secondary_reports_as_of(
                store.get_secondary_reports_by_delivery_id(d.delivery_id), request.as_of
            )
            for o in vis_out:
                peer_source_ids.add(o.report_id)
            for s in vis_sec:
                peer_source_ids.add(s.report_id)
            deliveries_info.append(
                {
                    "delivery_id": d.delivery_id,
                    "scope_id": d.scope_id,
                    "country": scope.country if scope else None,
                    "region": scope.region if scope else None,
                    "audience": scope.audience if scope else None,
                    "delivery_date": str(d.delivery_date),
                    "spend_usd": d.spend_usd,
                    "impressions": d.impressions,
                    "clicks": d.clicks,
                    "outcomes": [
                        {
                            "report_id": o.report_id,
                            "event": o.event,
                            "stage": o.stage,
                            "count": o.count,
                            "measurement_definition": o.measurement_definition,
                        }
                        for o in vis_out
                    ],
                    "secondary_reports": [
                        {
                            "report_id": s.report_id,
                            "metric": s.metric,
                            "numerator": s.numerator,
                            "denominator": s.denominator,
                            "window_days": s.window_days,
                        }
                        for s in vis_sec
                    ],
                }
            )

        peer_entries.append(
            {
                "ad_id": ad.ad_id,
                "brand": ad.brand,
                "ad_copy": ad.ad_copy,
                "cta": ad.cta,
                "media_paths": list(ad.media_paths),
                "deliveries": deliveries_info,
            }
        )

    return peer_entries, peer_source_ids


def build_locked_decision_metrics(
    store: DataStore,
    case_id: str,
    metrics_bundle: CaseMetricsBundle,
    plan: AllocationPlan,
) -> list[dict[str, Any]]:
    """Build output_json.md-compliant decision_metrics_json over eligible=1 scopes."""
    scopes_by_id = {s.scope_id: s for s in store.get_scopes_by_case_id(case_id)}
    cand_by_sa = {(c.scope_id, c.ad_id): c for c in plan.candidates}
    entries: list[dict[str, Any]] = []

    for m in metrics_bundle.scope_ad_metrics:
        sc = scopes_by_id.get(m.scope_id)
        if sc is None or sc.eligible is not True:
            continue

        cand = cand_by_sa.get((m.scope_id, m.ad_id))
        primary_dict = m.primary.model_dump()
        qual_outcomes = m.qualifying_outcomes

        if (
            plan.mode == "reservation_exclusive"
            and cand is not None
            and cand.projected_outcomes is not None
            and cand.primary_value is not None
        ):
            primary_dict = {
                "name": m.primary.name,
                "value": cand.primary_value,
                "unit": m.primary.unit,
                "status": "projected",
            }
            qual_outcomes = cand.projected_outcomes

        sec_dict = {
            "name": m.secondary.name,
            "value": m.secondary.value,
            "unit": m.secondary.unit,
            "status": m.secondary.status,
            "operator": m.secondary.operator,
            "limit": m.secondary.limit,
            "meets_limit": m.secondary.meets_limit,
        }

        entries.append(
            {
                "ad_variant_id": m.ad_id,
                "scope": {"scope_id": m.scope_id},
                "spend_usd": m.spend_usd,
                "qualifying_outcomes": qual_outcomes,
                "primary": primary_dict,
                "secondary": sec_dict,
            }
        )

    return entries


def _build_evidence_packet(
    store: DataStore,
    request: MarketingRequest,
    snapshot: TemporalCaseSnapshot,
    rules: ExtractedRules,
    media_report: MediaInspectionReport,
    metrics_bundle: CaseMetricsBundle,
    plan: AllocationPlan,
    locked_decision_metrics: list[dict[str, Any]],
    test_feasibilities: list[dict[str, Any]],
    peer_evidence: list[dict[str, Any]],
    compliance_notes: list[str],
    allowed_source_ids: set[str],
) -> dict[str, Any]:
    """Assemble the complete grounded, cutoff-filtered context packet for Gemini synthesis."""
    brief = store.get_campaign_brief(request.campaign_id)
    scopes = store.get_scopes_by_case_id(request.case_id)
    deliveries = store.get_deliveries_by_case_id(request.case_id)
    include_archive = bool(_ARCHIVE_MENTION_RE.search(request.question))

    scope_summaries = []
    for sc in scopes:
        if sc.eligible is not True and not include_archive:
            scope_summaries.append(
                {
                    "scope_id": sc.scope_id,
                    "eligible": False,
                    "country": sc.country,
                    "region": sc.region,
                    "channel": sc.channel,
                    "audience": sc.audience,
                }
            )
        else:
            scope_summaries.append(sc.model_dump())

    delivery_details: list[dict[str, Any]] = []
    scope_elig = {s.scope_id: (s.eligible is True) for s in scopes}
    for d in deliveries:
        is_elig = scope_elig.get(d.scope_id, False)
        if not is_elig and not include_archive:
            continue
        ad = store.get_ad(d.ad_id)
        out_rows = [
            {
                "report_id": o.report.report_id if o.report else None,
                "event": o.event,
                "stage": o.report.stage if o.report else None,
                "status": o.status,
                "count": o.count,
                "reported_on": str(o.report.reported_on) if o.report else None,
                "settles_on": str(o.settles_on) if o.settles_on else None,
                "settles_before_deadline": o.settles_before_deadline,
                "measurement_definition": o.report.measurement_definition if o.report else None,
            }
            for (did, _), o in sorted(snapshot.outcome_reports_by_key.items())
            if did == d.delivery_id
        ]
        sec_rows = [
            {
                "report_id": s.report.report_id if s.report else None,
                "metric": s.metric,
                "status": s.status,
                "numerator": s.numerator,
                "denominator": s.denominator,
                "window_days": s.report.window_days if s.report else None,
                "reported_on": str(s.report.reported_on) if s.report else None,
                "settles_on": str(s.settles_on) if s.settles_on else None,
                "settles_before_deadline": s.settles_before_deadline,
            }
            for (did, _), s in sorted(snapshot.secondary_reports_by_key.items())
            if did == d.delivery_id
        ]
        delivery_details.append(
            {
                "delivery_id": d.delivery_id,
                "scope_id": d.scope_id,
                "scope_eligible": is_elig,
                "ad_id": d.ad_id,
                "ad_copy": ad.ad_copy if ad else None,
                "cta": ad.cta if ad else None,
                "delivery_date": str(d.delivery_date),
                "spend_usd": d.spend_usd,
                "impressions": d.impressions,
                "clicks": d.clicks,
                "outcome_reports": out_rows,
                "secondary_reports": sec_rows,
            }
        )

    ab_details = [
        {
            "comparison_id": comp.comparison_id,
            "reported_on": str(comp.reported_on),
            "arms": [
                {
                    "arm_id": arm.arm_id,
                    "delivery_ids": list(arm.delivery_ids),
                    "ad_ids": list(arm.ad_ids),
                    "scope_ids": list(arm.scope_ids),
                    "spend_usd": arm.spend_usd,
                    "qualifying_outcomes": arm.qualifying_outcomes,
                    "primary": arm.primary.model_dump(),
                    "secondary": arm.secondary.model_dump(),
                    "assignment_method": arm.assignment_method,
                    "changed_element": arm.changed_element,
                    "held_fixed": arm.held_fixed,
                }
                for arm in comp.arms
            ],
        }
        for comp in metrics_bundle.ab_comparisons
    ]

    ad_limits_visible = []
    for (sid, aid), lb in sorted(snapshot.ad_limits_by_key.items()):
        ad_limits_visible.append(
            {
                "scope_id": sid,
                "ad_id": aid,
                "active_limit": lb.active_limit.model_dump() if lb.active_limit else None,
                "advisory_future_limits": [l.model_dump() for l in lb.advisory_future_limits],
            }
        )

    return {
        "request": request.model_dump(),
        "campaign_brief": {
            "campaign_id": brief.campaign_id,
            "title": brief.title,
            "brand": brief.brand,
            "about": brief.about,
            "primary_metric": brief.primary_metric,
            "qualifying_outcome": brief.qualifying_outcome,
            "total_budget_usd": brief.total_budget_usd,
            "testing_allowance_usd": brief.testing_allowance_usd,
            "decision_deadline_text": brief.decision_deadline_text,
        }
        if brief
        else None,
        "scopes": scope_summaries,
        "deliveries": delivery_details,
        "ad_limits": ad_limits_visible,
        "locked_decision_metrics": locked_decision_metrics,
        "locked_allocations": plan.to_allocations_json_dicts(),
        "locked_unallocated_budget_usd": plan.unallocated_budget_output,
        "allocation_mode": plan.mode,
        "candidate_evaluations": [c.model_dump() for c in plan.candidates],
        "ab_comparisons": ab_details,
        "creative_restrictions": [r.model_dump() for r in rules.creative_restrictions],
        "compliance_notes": compliance_notes,
        "media_inspection": media_report.model_dump(),
        "test_feasibilities": test_feasibilities,
        "peer_evidence": peer_evidence,
        "allowed_source_ids": sorted(allowed_source_ids),
    }


def _apply_locked_feasibility_fields(
    comparisons: list[SynthesizedComparison],
    feasibilities: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Lock test feasibility numeric fields on proposed comparisons when test specs exist."""
    result: list[dict[str, Any]] = []
    chosen_tf: Optional[dict[str, Any]] = None
    if len(feasibilities) == 1:
        chosen_tf = feasibilities[0]["result"]
    elif len(feasibilities) > 1:
        feasible_ones = [f["result"] for f in feasibilities if f["result"]["is_feasible"]]
        chosen_tf = feasible_ones[0] if feasible_ones else feasibilities[0]["result"]

    for comp in comparisons:
        d = comp.model_dump(exclude_none=True)
        if comp.status == "proposed":
            d["comparison_id"] = None
            if chosen_tf is not None:
                d["estimated_cost_usd"] = (
                    int(chosen_tf["estimated_cost_usd"])
                    if float(chosen_tf["estimated_cost_usd"]).is_integer()
                    else chosen_tf["estimated_cost_usd"]
                )
                d["available_for_test_usd"] = (
                    int(chosen_tf["available_for_test_usd"])
                    if float(chosen_tf["available_for_test_usd"]).is_integer()
                    else chosen_tf["available_for_test_usd"]
                )
                d["fits_budget"] = chosen_tf["fits_budget"]
                if chosen_tf.get("fits_deadline") is not None:
                    d["fits_deadline"] = chosen_tf["fits_deadline"]
        result.append(d)
    return result


class CampaignAgent:
    """End-to-end grounded agent combining Phases 1-5 with Google Gemini synthesis and validation."""

    def __init__(
        self,
        store: DataStore,
        synthesis_backend: SynthesisBackend,
        telemetry: Optional[TelemetryTracker] = None,
        rule_fallback: Optional[LLMRuleFallbackClient] = None,
        vision_backend: Optional[VisionBackend] = None,
        media_cache_path: Optional[Path] = None,
        traces_dir: Optional[Path] = None,
        max_repairs: int = 2,
    ) -> None:
        self.store = store
        self.synthesis_backend = synthesis_backend
        self.telemetry = telemetry or TelemetryTracker()
        self.rule_fallback = rule_fallback
        self.media_inspector = MediaInspector(
            vision_backend=vision_backend,
            cache_path=media_cache_path,
        )
        self.traces_dir = traces_dir
        self.max_repairs = max_repairs

    @classmethod
    def from_env(
        cls,
        store: Optional[DataStore] = None,
        config: Optional[ProjectConfig] = None,
        model: Optional[str] = None,
        complex_model: Optional[str] = None,
        vision_model: Optional[str] = None,
        use_media_cache: bool = True,
    ) -> CampaignAgent:
        """Construct a live Gemini-backed CampaignAgent loading credentials from environment/.env."""
        cfg = config or get_config(validate=True)
        load_dotenv(dotenv_path=cfg.project_root / ".env", override=False)
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "GEMINI_API_KEY is not set in environment or .env"
            )

        data_store = store or DataStore.from_config(cfg)
        telemetry = TelemetryTracker()
        client = genai.Client(
            api_key=api_key,
            http_options=genai_types.HttpOptions(
                timeout=120_000,
                retry_options=genai_types.HttpRetryOptions(attempts=1),
            ),
        )

        default_mdl = model or cfg.gemini_model
        complex_mdl = complex_model or os.getenv("GEMINI_COMPLEX_MODEL") or default_mdl
        vision_mdl = vision_model or os.getenv("GEMINI_VISION_MODEL") or default_mdl

        rule_fb = GeminiRuleFallbackClient(client=client, model=default_mdl, telemetry=telemetry)
        vision_be = GeminiVisionBackend(client=client, model=vision_mdl, telemetry=telemetry)
        synth_be = GeminiSynthesisBackend(
            client=client,
            default_model=default_mdl,
            complex_model=complex_mdl,
            telemetry=telemetry,
        )
        return cls(
            store=data_store,
            synthesis_backend=synth_be,
            telemetry=telemetry,
            rule_fallback=rule_fb,
            vision_backend=vision_be,
            media_cache_path=cfg.media_cache_json if use_media_cache else None,
            traces_dir=cfg.traces_dir,
        )

    def run_case(self, case_id: str) -> AgentCaseResult:
        request = self.store.get_request_by_case_id(case_id)
        if request is None:
            raise KeyError(f"Unknown case_id: {case_id!r}")

        # 1. Temporal snapshot (Phase 2)
        snap = build_temporal_case_snapshot(self.store, case_id)

        # 2. Rule extraction (Phase 5)
        rules = extract_case_rules(
            self.store, case_id, snapshot=snap, llm_fallback=self.rule_fallback
        )

        # 3. Selective creative & media inspection (Phase 5)
        vision_be = self.media_inspector._vision_backend
        if isinstance(vision_be, GeminiVisionBackend):
            vision_be.set_thread_case_id(case_id)
        media_report = self.media_inspector.inspect_case_media(
            self.store, case_id, snapshot=snap, extracted_rules=rules
        )

        # 4. Creative compliance bridge -> blocked_scope_ads
        compliance_blocked, compliance_notes = evaluate_creative_compliance(
            self.store, rules, media_report
        )

        # 5. Deterministic metrics & budget allocation (Phases 3 & 4 — LOCKED)
        alloc_opts = rules.to_allocation_options(
            extra_blocked_scope_ads=compliance_blocked
        )
        incentive_override = 0.0 if alloc_opts.incentive_already_netted else None
        metrics_bundle = compute_case_metrics(
            self.store,
            case_id,
            snapshot=snap,
            per_ad_outcome_values=alloc_opts.per_ad_outcome_values or None,
            incentive_cost_override_usd=incentive_override,
        )
        plan = allocate_case(
            self.store,
            case_id,
            snapshot=snap,
            metrics_bundle=metrics_bundle,
            options=alloc_opts,
        )

        test_feasibilities: list[dict[str, Any]] = []
        if rules.test_specs:
            for ts in rules.test_specs:
                tf = evaluate_test_feasibility(
                    ts.spec, available_for_test_usd=plan.unallocated_budget_usd
                )
                test_feasibilities.append(
                    {
                        "slot_name": ts.name,
                        "source_id": ts.source_id,
                        "spec": ts.spec.model_dump(),
                        "result": tf.model_dump(),
                    }
                )
            if plan.test_feasibility is None and len(test_feasibilities) >= 1:
                chosen_tf = TestFeasibilityResult.model_validate(
                    test_feasibilities[0]["result"]
                )
                plan = plan.model_copy(update={"test_feasibility": chosen_tf})

        locked_dm = build_locked_decision_metrics(
            self.store, case_id, metrics_bundle, plan
        )
        peer_evidence, peer_source_ids = collect_peer_evidence(self.store, request)
        allowed_sources = collect_allowed_source_ids(
            self.store, case_id, snap, extra_source_ids=peer_source_ids
        )

        evidence_packet = _build_evidence_packet(
            store=self.store,
            request=request,
            snapshot=snap,
            rules=rules,
            media_report=media_report,
            metrics_bundle=metrics_bundle,
            plan=plan,
            locked_decision_metrics=locked_dm,
            test_feasibilities=test_feasibilities,
            peer_evidence=peer_evidence,
            compliance_notes=compliance_notes,
            allowed_source_ids=allowed_sources,
        )

        is_complex = bool(
            snap.ab_tests
            or rules.creative_restrictions
            or media_report.inspection_triggered
            or peer_evidence
            or len(test_feasibilities) > 1
        )
        require_tf = bool(rules.test_specs)

        # 6. Gemini structured synthesis + max 2 targeted repairs
        synth = self.synthesis_backend.synthesize(
            case_id=case_id, evidence_packet=evidence_packet, is_complex=is_complex
        )

        def _assemble_row(s: SynthesisOutput) -> OutputRowModel:
            creatives = [c.model_dump(exclude_none=True) for c in s.creative_recommendations]
            comps = _apply_locked_feasibility_fields(s.comparisons, test_feasibilities)
            refs = [r.model_dump() for r in s.evidence_refs]
            cited_ids = {str(r.get("source_id", "")).strip() for r in refs}
            if case_id not in cited_ids and case_id in allowed_sources:
                refs.insert(
                    0,
                    {
                        "source_id": case_id,
                        "detail": (
                            f"Request parameters: budget ${request.budget_usd:g}, "
                            f"objective {request.objective}, cutoff {request.as_of}."
                        ),
                    },
                )
                cited_ids.add(case_id)
            if (
                evidence_packet.get("campaign_brief") is not None
                and request.campaign_id not in cited_ids
                and request.campaign_id in allowed_sources
            ):
                brief_info = evidence_packet["campaign_brief"]
                refs.insert(
                    1 if len(refs) >= 1 else 0,
                    {
                        "source_id": request.campaign_id,
                        "detail": (
                            f"Campaign brief ({brief_info.get('brand', request.campaign_id)}): "
                            f"qualifying outcome and primary metric criteria."
                        ),
                    },
                )
            return OutputRowModel(
                case_id=case_id,
                allocations=plan.to_allocations_json_dicts(),
                unallocated_budget_usd=plan.unallocated_budget_output,
                decision_metrics=locked_dm,
                creative_recommendations=creatives,
                comparisons=comps,
                evidence_refs=refs,
                rationale=s.rationale,
            )

        output_row = _assemble_row(synth)
        validation = validate_case_output(
            row=output_row,
            store=self.store,
            snapshot=snap,
            plan=plan,
            metrics_bundle=metrics_bundle,
            allowed_source_ids=allowed_sources,
            require_test_feasibility=require_tf,
        )

        repairs = 0
        while not validation.is_valid and repairs < self.max_repairs:
            repairs += 1
            synth = self.synthesis_backend.repair(
                case_id=case_id,
                evidence_packet=evidence_packet,
                previous_output=synth,
                validation_errors=validation.errors,
                is_complex=is_complex,
            )
            output_row = _assemble_row(synth)
            validation = validate_case_output(
                row=output_row,
                store=self.store,
                snapshot=snap,
                plan=plan,
                metrics_bundle=metrics_bundle,
                allowed_source_ids=allowed_sources,
                require_test_feasibility=require_tf,
            )

        trace_path: Optional[Path] = None
        if self.traces_dir is not None:
            trace_payload = {
                "case_id": case_id,
                "campaign_id": request.campaign_id,
                "as_of": str(request.as_of),
                "decision_deadline": str(request.decision_deadline),
                "rules": rules.model_dump(),
                "compliance_notes": compliance_notes,
                "media_inspection": media_report.model_dump(),
                "locked_allocations": plan.to_allocations_json_dicts(),
                "locked_unallocated_budget_usd": plan.unallocated_budget_output,
                "locked_decision_metrics": locked_dm,
                "test_feasibilities": test_feasibilities,
                "allowed_source_ids": sorted(allowed_sources),
                "llm_calls": [c.model_dump() for c in self.telemetry.get_calls(case_id)],
                "repair_attempts": repairs,
                "validation": validation.model_dump(),
                "output_row": output_row.model_dump(),
            }
            trace_path = self.telemetry.record_trace(
                case_id=case_id,
                trace_payload=trace_payload,
                traces_dir=self.traces_dir,
            )

        return AgentCaseResult(
            case_id=case_id,
            output_row=output_row,
            validation=validation,
            repair_attempts=repairs,
            trace_path=trace_path,
        )
