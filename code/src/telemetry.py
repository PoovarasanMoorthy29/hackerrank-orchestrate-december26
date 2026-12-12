"""Phase 6: Thread-safe telemetry tracking, cost estimation, trace sanitization, and usage reporting."""

from __future__ import annotations

import json
import os
import re
import tempfile
import threading
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Optional

from .models import StrictModel

# Pricing in USD per 1,000,000 tokens for Gemini models
MODEL_PRICING_PER_1M: dict[str, dict[str, float]] = {
    "gemini-3.8-flash": {"input": 0.15, "cached_input": 0.0375, "output": 0.60},
    "gemini-3.7-flash": {"input": 0.15, "cached_input": 0.0375, "output": 0.60},
    "gemini-3.6-flash": {"input": 0.15, "cached_input": 0.0375, "output": 0.60},
    "gemini-3.5-flash": {"input": 0.15, "cached_input": 0.0375, "output": 0.60},
    "gemini-3.5-flash-lite": {"input": 0.075, "cached_input": 0.01875, "output": 0.30},
    "gemini-3.1-flash-lite": {"input": 0.075, "cached_input": 0.01875, "output": 0.30},
    "gemini-2.5-flash": {"input": 0.15, "cached_input": 0.0375, "output": 0.60},
    "gemini-2.5-flash-lite": {"input": 0.075, "cached_input": 0.01875, "output": 0.30},
    "gemini-2.5-pro": {"input": 1.25, "cached_input": 0.3125, "output": 10.00},
    "gemini-2.0-flash": {"input": 0.10, "cached_input": 0.025, "output": 0.40},
}

_SENSITIVE_KEY_RE = re.compile(
    r"(api_key|apikey|secret|password|authorization|bearer|cookie|private_key|x-goog-api-key)",
    re.IGNORECASE,
)
_SENSITIVE_VALUE_RE = re.compile(
    r"(AIza[0-9A-Za-z_\-]{20,}|Bearer\s+[A-Za-z0-9_\-\.]+|(?:gemini_api_key|api_key|x-goog-api-key)\s*[:=]\s*[^\s,;'\"]+)",
    re.IGNORECASE,
)


def sanitize_text(text: str) -> str:
    """Redact credentials, API keys, and sensitive tokens from log/error strings."""
    cleaned = _SENSITIVE_VALUE_RE.sub("[REDACTED]", text)
    env_key = os.getenv("GEMINI_API_KEY", "").strip()
    if env_key:
        cleaned = cleaned.replace(env_key, "[REDACTED]")
    return cleaned


def lookup_model_pricing(model: str) -> dict[str, float]:
    """Return USD/1M pricing for an exact or versioned Gemini model name."""
    if model in MODEL_PRICING_PER_1M:
        return MODEL_PRICING_PER_1M[model]
    for prefix, rates in sorted(
        MODEL_PRICING_PER_1M.items(), key=lambda kv: len(kv[0]), reverse=True
    ):
        if model.startswith(prefix):
            return rates
    return MODEL_PRICING_PER_1M["gemini-2.5-flash"]


def estimate_call_cost_usd(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cached_input_tokens: int = 0,
) -> float:
    """Estimate call cost in USD from input, cached input, and output token counts."""
    rates = lookup_model_pricing(model)
    uncached_input = max(0, input_tokens - cached_input_tokens)
    cost = (
        (uncached_input / 1_000_000.0) * rates["input"]
        + (cached_input_tokens / 1_000_000.0) * rates["cached_input"]
        + (output_tokens / 1_000_000.0) * rates["output"]
    )
    return round(cost, 8)


def sanitize_trace_data(obj: Any) -> Any:
    """Recursively redact any sensitive keys or credential-like string values."""
    if isinstance(obj, dict):
        cleaned: dict[str, Any] = {}
        for key, val in obj.items():
            key_str = str(key)
            if _SENSITIVE_KEY_RE.search(key_str):
                cleaned[key_str] = "[REDACTED]"
            else:
                cleaned[key_str] = sanitize_trace_data(val)
        return cleaned
    if isinstance(obj, (list, tuple)):
        return [sanitize_trace_data(item) for item in obj]
    if isinstance(obj, str):
        return sanitize_text(obj)
    return obj


class ModelCallRecord(StrictModel):
    """Single recorded Gemini LLM or vision model call."""

    case_id: str
    stage: Literal["rule_fallback", "vision_inspect", "synthesize", "repair", "eval_judge"]
    provider: str = "google"
    model: str
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    estimated_cost_usd: float = 0.0
    cache_hit: bool = False
    timestamp_utc: str


class ModelUsageBreakdown(StrictModel):
    """Aggregated usage metrics for one (provider, model) pair."""

    provider: str
    model: str
    calls: int
    input_tokens: int
    cached_input_tokens: int
    output_tokens: int
    total_tokens: int
    estimated_cost_usd: float


class UsageSummary(StrictModel):
    """Run-wide token and cost summary with per-request averages."""

    num_requests: int
    total_calls: int
    total_input_tokens: int
    total_cached_input_tokens: int
    total_output_tokens: int
    total_tokens: int
    avg_tokens_per_request: float
    total_estimated_cost_usd: float
    avg_cost_per_request_usd: float
    by_model: tuple[ModelUsageBreakdown, ...]


class TelemetryTracker:
    """Thread-safe collector for model usage records and sanitized per-case traces."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._calls: list[ModelCallRecord] = []

    def record_call(
        self,
        case_id: str,
        stage: Literal["rule_fallback", "vision_inspect", "synthesize", "repair", "eval_judge"],
        model: str,
        input_tokens: int,
        output_tokens: int,
        latency_ms: float,
        cached_input_tokens: int = 0,
        provider: str = "google",
        cache_hit: bool = False,
    ) -> ModelCallRecord:
        total = input_tokens + output_tokens
        cost = (
            0.0
            if cache_hit
            else estimate_call_cost_usd(
                model=model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cached_input_tokens=cached_input_tokens,
            )
        )
        rec = ModelCallRecord(
            case_id=case_id,
            stage=stage,
            provider=provider,
            model=model,
            input_tokens=input_tokens,
            cached_input_tokens=cached_input_tokens,
            output_tokens=output_tokens,
            total_tokens=total,
            latency_ms=round(latency_ms, 2),
            estimated_cost_usd=cost,
            cache_hit=cache_hit,
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
        )
        with self._lock:
            self._calls.append(rec)
        return rec

    def get_calls(self, case_id: Optional[str] = None) -> list[ModelCallRecord]:
        with self._lock:
            if case_id is None:
                return list(self._calls)
            return [c for c in self._calls if c.case_id == case_id]

    def import_calls(
        self,
        case_id: str,
        calls: list[dict[str, Any] | ModelCallRecord],
    ) -> int:
        """Restore sanitized call records for a resumed/recovered case if not already tracked."""
        parsed: list[ModelCallRecord] = []
        for item in calls:
            if isinstance(item, ModelCallRecord):
                parsed.append(item)
            elif isinstance(item, dict):
                try:
                    parsed.append(ModelCallRecord.model_validate(item))
                except Exception:
                    continue
        if not parsed:
            return 0
        with self._lock:
            if any(c.case_id == case_id for c in self._calls):
                return 0
            self._calls.extend(parsed)
        return len(parsed)

    def record_trace(
        self,
        case_id: str,
        trace_payload: dict[str, Any],
        traces_dir: Path,
    ) -> Path:
        """Sanitize and atomically write a per-case execution trace JSON file."""
        traces_dir.mkdir(parents=True, exist_ok=True)
        sanitized = sanitize_trace_data(trace_payload)
        out_path = traces_dir / f"{case_id}.json"
        payload_text = json.dumps(sanitized, indent=2, sort_keys=True, default=str)
        tmp_path: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="\n",
                dir=traces_dir,
                prefix=f".{case_id}.",
                suffix=".tmp",
                delete=False,
            ) as tmp:
                tmp_path = Path(tmp.name)
                tmp.write(payload_text)
                tmp.flush()
                os.fsync(tmp.fileno())
            os.replace(tmp_path, out_path)
        finally:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
        return out_path

    def summarize(self, num_requests: int) -> UsageSummary:
        """Aggregate per-model totals and overall per-request averages."""
        with self._lock:
            calls = list(self._calls)

        grouped: dict[tuple[str, str], list[ModelCallRecord]] = defaultdict(list)
        for c in calls:
            grouped[(c.provider, c.model)].append(c)

        breakdowns: list[ModelUsageBreakdown] = []
        for (provider, model), items in sorted(grouped.items()):
            breakdowns.append(
                ModelUsageBreakdown(
                    provider=provider,
                    model=model,
                    calls=len(items),
                    input_tokens=sum(i.input_tokens for i in items),
                    cached_input_tokens=sum(i.cached_input_tokens for i in items),
                    output_tokens=sum(i.output_tokens for i in items),
                    total_tokens=sum(i.total_tokens for i in items),
                    estimated_cost_usd=round(
                        sum(i.estimated_cost_usd for i in items), 6
                    ),
                )
            )

        total_in = sum(b.input_tokens for b in breakdowns)
        total_cached = sum(b.cached_input_tokens for b in breakdowns)
        total_out = sum(b.output_tokens for b in breakdowns)
        total_tok = sum(b.total_tokens for b in breakdowns)
        total_cost = round(sum(b.estimated_cost_usd for b in breakdowns), 6)
        denom = max(1, num_requests)

        return UsageSummary(
            num_requests=num_requests,
            total_calls=len(calls),
            total_input_tokens=total_in,
            total_cached_input_tokens=total_cached,
            total_output_tokens=total_out,
            total_tokens=total_tok,
            avg_tokens_per_request=round(total_tok / denom, 2),
            total_estimated_cost_usd=total_cost,
            avg_cost_per_request_usd=round(total_cost / denom, 6),
            by_model=tuple(breakdowns),
        )

    def render_usage_report_md(
        self,
        num_requests: int,
        run_label: str = "scored",
    ) -> str:
        """Render markdown token and cost report matching problem_statement.md."""
        s = self.summarize(num_requests=num_requests)
        lines = [
            f"# Token Usage and Cost Analysis ({run_label})",
            "",
            f"- **Requests processed:** {s.num_requests}",
            f"- **Total model calls:** {s.total_calls}",
            f"- **Total input tokens:** {s.total_input_tokens:,} (cached: {s.total_cached_input_tokens:,})",
            f"- **Total output tokens:** {s.total_output_tokens:,}",
            f"- **Total tokens:** {s.total_tokens:,}",
            f"- **Average tokens per request:** {s.avg_tokens_per_request:,.2f}",
            f"- **Estimated total cost (USD):** ${s.total_estimated_cost_usd:.6f}",
            f"- **Estimated cost per request (USD):** ${s.avg_cost_per_request_usd:.6f}",
            "",
            "## Per-Model Breakdown",
            "",
            "| Provider | Model | Calls | Input Tokens | Cached Input | Output Tokens | Total Tokens | Estimated Cost (USD) |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for b in s.by_model:
            lines.append(
                f"| {b.provider} | {b.model} | {b.calls} | {b.input_tokens:,} | "
                f"{b.cached_input_tokens:,} | {b.output_tokens:,} | {b.total_tokens:,} | "
                f"${b.estimated_cost_usd:.6f} |"
            )
        if not s.by_model:
            lines.append("| - | - | 0 | 0 | 0 | 0 | 0 | $0.000000 |")
        lines.append("")
        return "\n".join(lines)

    def write_usage_report(
        self,
        path: Path,
        num_requests: int,
        run_label: str = "scored",
    ) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        content = self.render_usage_report_md(num_requests=num_requests, run_label=run_label)
        path.write_text(content, encoding="utf-8", newline="\n")
        return path
