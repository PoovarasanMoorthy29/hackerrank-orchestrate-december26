"""Persistent JSONL checkpointing, partial/atomic CSV writing, and validated resume/trace recovery."""

from __future__ import annotations

import csv
import json
import os
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from pydantic import ValidationError

from .agent import (
    AgentCaseResult,
    collect_peer_evidence,
    evaluate_creative_compliance,
)
from .allocator import TestFeasibilityResult, allocate_case, evaluate_test_feasibility
from .data_store import DataStore
from .media_inspector import MediaInspectionReport
from .metrics_engine import compute_case_metrics
from .models import StrictModel
from .rule_extractor import extract_case_rules
from .telemetry import TelemetryTracker, sanitize_trace_data
from .temporal import build_temporal_case_snapshot
from .validator import (
    OUTPUT_CSV_HEADER,
    OutputRowModel,
    ValidationResult,
    collect_allowed_source_ids,
    validate_case_output,
    validate_output_csv,
)


class CheckpointRecord(StrictModel):
    """Single validated checkpoint entry persisted as one JSONL line."""

    case_id: str
    output_row: OutputRowModel
    validation: ValidationResult
    repair_attempts: int = 0
    trace_path: Optional[str] = None
    completed_at_utc: str
    llm_calls: tuple[dict[str, Any], ...] = ()
    media_inspection: Optional[dict[str, Any]] = None
    recovered_from_trace: bool = False


class ResumeLoadReport(StrictModel):
    """Summary of records loaded from checkpoint JSONL and recovered from traces."""

    loaded_from_checkpoint: int = 0
    rejected_checkpoint_records: int = 0
    recovered_from_traces: int = 0
    rejected_traces: int = 0
    total_valid_completed: int = 0
    warning_cases: int = 0


def _sanitize_media_inspection_dict(
    raw_mi: Optional[dict[str, Any]],
) -> Optional[dict[str, Any]]:
    """Strip non-boolean redacted values from compliance_matches so Pydantic validation succeeds."""
    if not isinstance(raw_mi, dict):
        return None
    mi_copy = json.loads(json.dumps(raw_mi))
    ads_insp = mi_copy.get("ads_inspected")
    if isinstance(ads_insp, list):
        for ad_insp in ads_insp:
            if isinstance(ad_insp, dict) and isinstance(
                ad_insp.get("compliance_matches"), dict
            ):
                ad_insp["compliance_matches"] = {
                    str(k): v
                    for k, v in ad_insp["compliance_matches"].items()
                    if isinstance(v, bool)
                }
    return mi_copy


def validate_recovered_output_row(
    store: DataStore,
    case_id: str,
    row: OutputRowModel,
    media_inspection_raw: Optional[dict[str, Any]] = None,
) -> ValidationResult:
    """Validate an OutputRowModel offline against dataset rules, temporal cutoff, and schema."""
    if row.case_id != case_id:
        return ValidationResult(
            is_valid=False,
            errors=(f"Row case_id {row.case_id!r} does not match expected {case_id!r}",),
        )
    req = store.get_request_by_case_id(case_id)
    if req is None:
        return ValidationResult(
            is_valid=False,
            errors=(f"Unknown case_id {case_id!r} in dataset",),
        )

    try:
        csv_dict = row.to_csv_dict()
        for col in (
            "allocations_json",
            "decision_metrics_json",
            "creative_recommendations_json",
            "comparisons_json",
            "evidence_refs_json",
        ):
            parsed = json.loads(csv_dict[col])
            if not isinstance(parsed, list):
                return ValidationResult(
                    is_valid=False, errors=(f"{col} must serialize as a JSON list",)
                )
    except Exception as exc:
        return ValidationResult(
            is_valid=False, errors=(f"CSV serialization error: {exc}",)
        )

    snap = build_temporal_case_snapshot(store, case_id)
    rules = extract_case_rules(store, case_id, snapshot=snap, llm_fallback=None)
    if rules.unresolved_signals:
        return ValidationResult(
            is_valid=False,
            errors=("Deterministic rule extraction left unresolved signals",),
        )

    cleaned_mi = _sanitize_media_inspection_dict(media_inspection_raw)
    if cleaned_mi is not None:
        try:
            media_report = MediaInspectionReport.model_validate(cleaned_mi)
            if media_report.case_id != case_id:
                return ValidationResult(
                    is_valid=False,
                    errors=(
                        f"media_inspection case_id {media_report.case_id!r} != {case_id!r}",
                    ),
                )
        except ValidationError as exc:
            return ValidationResult(
                is_valid=False,
                errors=(f"Invalid media_inspection payload: {exc}",),
            )
    else:
        media_report = MediaInspectionReport(
            case_id=case_id, inspection_triggered=False
        )

    compliance_blocked, _ = evaluate_creative_compliance(store, rules, media_report)
    alloc_opts = rules.to_allocation_options(extra_blocked_scope_ads=compliance_blocked)
    incentive_override = 0.0 if alloc_opts.incentive_already_netted else None
    metrics_bundle = compute_case_metrics(
        store,
        case_id,
        snapshot=snap,
        per_ad_outcome_values=alloc_opts.per_ad_outcome_values or None,
        incentive_cost_override_usd=incentive_override,
    )
    plan = allocate_case(
        store,
        case_id,
        snapshot=snap,
        metrics_bundle=metrics_bundle,
        options=alloc_opts,
    )
    if rules.test_specs and plan.test_feasibility is None:
        tf = evaluate_test_feasibility(
            rules.test_specs[0].spec,
            available_for_test_usd=plan.unallocated_budget_usd,
        )
        plan = plan.model_copy(
            update={"test_feasibility": TestFeasibilityResult.model_validate(tf.model_dump())}
        )

    _, peer_source_ids = collect_peer_evidence(store, req)
    allowed_sources = collect_allowed_source_ids(
        store, case_id, snap, extra_source_ids=peer_source_ids
    )
    return validate_case_output(
        row=row,
        store=store,
        snapshot=snap,
        plan=plan,
        metrics_bundle=metrics_bundle,
        allowed_source_ids=allowed_sources,
        require_test_feasibility=bool(rules.test_specs),
    )


def _atomic_write_csv(
    target_path: Path,
    rows: list[OutputRowModel],
) -> None:
    """Atomically write OutputRowModel rows to target_path with LF endings and fsync."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=target_path.parent,
            prefix=f".{target_path.stem}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = Path(tmp.name)
            writer = csv.DictWriter(
                tmp, fieldnames=OUTPUT_CSV_HEADER, lineterminator="\n"
            )
            writer.writeheader()
            for row in rows:
                writer.writerow(row.to_csv_dict())
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_path, target_path)
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _atomic_write_jsonl(
    target_path: Path,
    records: list[CheckpointRecord],
) -> None:
    """Atomically rewrite JSONL checkpoint file with fsync."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=target_path.parent,
            prefix=f".{target_path.stem}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = Path(tmp.name)
            for rec in records:
                sanitized = sanitize_trace_data(rec.model_dump())
                tmp.write(
                    json.dumps(sanitized, ensure_ascii=False, separators=(",", ":"))
                    + "\n"
                )
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_path, target_path)
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


class CheckpointStore:
    """Thread-safe persistent JSONL checkpoint store with duplicate prevention and atomic CSV output."""

    def __init__(
        self,
        checkpoint_path: Path,
        partial_csv_path: Path,
        ordered_case_ids: list[str],
    ) -> None:
        self.checkpoint_path = checkpoint_path
        self.partial_csv_path = partial_csv_path
        self.ordered_case_ids = list(ordered_case_ids)
        self._target_id_set = set(ordered_case_ids)
        self._lock = threading.RLock()
        self._records_by_id: dict[str, CheckpointRecord] = {}

    @property
    def completed_ids(self) -> set[str]:
        with self._lock:
            return set(self._records_by_id.keys())

    @property
    def completed_count(self) -> int:
        with self._lock:
            return len(self._records_by_id)

    def initialize_fresh(self) -> None:
        """Reset checkpoint and partial CSV files for a fresh non-resume run."""
        with self._lock:
            self._records_by_id.clear()
            _atomic_write_jsonl(self.checkpoint_path, [])
            _atomic_write_csv(self.partial_csv_path, [])

    def _append_record_locked(self, record: CheckpointRecord) -> None:
        """Append a single validated record to JSONL with flush and fsync."""
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        sanitized = sanitize_trace_data(record.model_dump())
        line = json.dumps(sanitized, ensure_ascii=False, separators=(",", ":")) + "\n"
        with self.checkpoint_path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())

    def save_case_result(
        self,
        result: AgentCaseResult,
        llm_calls: Optional[list[Any]] = None,
        media_inspection: Optional[dict[str, Any]] = None,
        write_partial: bool = True,
    ) -> bool:
        """Immediately persist a valid completed case, preventing duplicate case IDs."""
        if not result.validation.is_valid:
            return False

        if media_inspection is None and result.trace_path is not None and result.trace_path.is_file():
            try:
                tdata = json.loads(result.trace_path.read_text(encoding="utf-8"))
                if isinstance(tdata, dict) and isinstance(tdata.get("media_inspection"), dict):
                    media_inspection = tdata["media_inspection"]
            except (OSError, json.JSONDecodeError):
                pass

        serialized_calls = tuple(
            sanitize_trace_data(
                c.model_dump() if hasattr(c, "model_dump") else dict(c)
            )
            for c in (llm_calls or [])
        )
        rec = CheckpointRecord(
            case_id=result.case_id,
            output_row=result.output_row,
            validation=result.validation,
            repair_attempts=result.repair_attempts,
            trace_path=str(result.trace_path) if result.trace_path else None,
            completed_at_utc=datetime.now(timezone.utc).isoformat(),
            llm_calls=serialized_calls,
            media_inspection=_sanitize_media_inspection_dict(media_inspection),
            recovered_from_trace=False,
        )
        with self._lock:
            if result.case_id in self._records_by_id:
                return False
            self._append_record_locked(rec)
            self._records_by_id[result.case_id] = rec
            if write_partial:
                self.write_partial_csv()
            return True

    def load_and_recover(
        self,
        store: DataStore,
        traces_dir: Optional[Path] = None,
        telemetry: Optional[TelemetryTracker] = None,
    ) -> ResumeLoadReport:
        """Load valid checkpoint records and recover valid rows from traces_dir."""
        with self._lock:
            self._records_by_id.clear()
            loaded_cp = 0
            rejected_cp = 0
            recovered_traces = 0
            rejected_traces = 0
            needs_cp_rewrite = False

            if self.checkpoint_path.is_file():
                with self.checkpoint_path.open("r", encoding="utf-8") as handle:
                    for raw_line in handle:
                        line = raw_line.strip()
                        if not line:
                            continue
                        try:
                            payload = json.loads(line)
                            rec = CheckpointRecord.model_validate(payload)
                        except (json.JSONDecodeError, ValidationError, ValueError):
                            rejected_cp += 1
                            needs_cp_rewrite = True
                            continue

                        if (
                            rec.case_id not in self._target_id_set
                            or not rec.validation.is_valid
                            or bool(rec.validation.errors)
                        ):
                            rejected_cp += 1
                            needs_cp_rewrite = True
                            continue

                        if rec.case_id in self._records_by_id:
                            rejected_cp += 1
                            needs_cp_rewrite = True
                            continue

                        mi_raw = rec.media_inspection
                        if mi_raw is None and traces_dir is not None:
                            trace_file = traces_dir / f"{rec.case_id}.json"
                            if trace_file.is_file():
                                try:
                                    tdata = json.loads(
                                        trace_file.read_text(encoding="utf-8")
                                    )
                                    if isinstance(tdata, dict):
                                        mi_raw = tdata.get("media_inspection")
                                except (OSError, json.JSONDecodeError):
                                    pass

                        vr = validate_recovered_output_row(
                            store,
                            rec.case_id,
                            rec.output_row,
                            media_inspection_raw=mi_raw,
                        )
                        if not vr.is_valid:
                            rejected_cp += 1
                            needs_cp_rewrite = True
                            continue

                        self._records_by_id[rec.case_id] = rec
                        loaded_cp += 1
                        if telemetry is not None and rec.llm_calls:
                            telemetry.import_calls(rec.case_id, list(rec.llm_calls))

            if needs_cp_rewrite:
                ordered_existing = [
                    self._records_by_id[cid]
                    for cid in self.ordered_case_ids
                    if cid in self._records_by_id
                ]
                _atomic_write_jsonl(self.checkpoint_path, ordered_existing)

            if traces_dir is not None and traces_dir.is_dir():
                for cid in self.ordered_case_ids:
                    if cid in self._records_by_id:
                        continue
                    trace_path = traces_dir / f"{cid}.json"
                    if not trace_path.is_file():
                        continue
                    try:
                        trace_data = json.loads(trace_path.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError):
                        rejected_traces += 1
                        continue
                    if not isinstance(trace_data, dict):
                        rejected_traces += 1
                        continue
                    if trace_data.get("case_id") != cid:
                        rejected_traces += 1
                        continue

                    val_raw = trace_data.get("validation")
                    if not isinstance(val_raw, dict):
                        rejected_traces += 1
                        continue
                    try:
                        val_obj = ValidationResult.model_validate(val_raw)
                    except ValidationError:
                        rejected_traces += 1
                        continue
                    if not val_obj.is_valid or bool(val_obj.errors):
                        rejected_traces += 1
                        continue

                    req = store.get_request_by_case_id(cid)
                    if req is None:
                        rejected_traces += 1
                        continue
                    if (
                        trace_data.get("as_of") != str(req.as_of)
                        or trace_data.get("campaign_id") != req.campaign_id
                    ):
                        rejected_traces += 1
                        continue

                    raw_row = trace_data.get("output_row")
                    if not isinstance(raw_row, dict):
                        rejected_traces += 1
                        continue
                    try:
                        row_obj = OutputRowModel.model_validate(raw_row)
                    except ValidationError:
                        rejected_traces += 1
                        continue

                    mi_raw = trace_data.get("media_inspection")
                    vr = validate_recovered_output_row(
                        store,
                        cid,
                        row_obj,
                        media_inspection_raw=mi_raw if isinstance(mi_raw, dict) else None,
                    )
                    if not vr.is_valid:
                        rejected_traces += 1
                        continue

                    calls_raw = trace_data.get("llm_calls")
                    calls_tuple = tuple(
                        sanitize_trace_data(c)
                        for c in (calls_raw if isinstance(calls_raw, list) else [])
                        if isinstance(c, dict)
                    )
                    rec = CheckpointRecord(
                        case_id=cid,
                        output_row=row_obj,
                        validation=val_obj,
                        repair_attempts=int(trace_data.get("repair_attempts") or 0),
                        trace_path=str(trace_path),
                        completed_at_utc=datetime.now(timezone.utc).isoformat(),
                        llm_calls=calls_tuple,
                        media_inspection=_sanitize_media_inspection_dict(
                            mi_raw if isinstance(mi_raw, dict) else None
                        ),
                        recovered_from_trace=True,
                    )
                    self._append_record_locked(rec)
                    self._records_by_id[cid] = rec
                    recovered_traces += 1
                    if telemetry is not None and calls_tuple:
                        telemetry.import_calls(cid, list(calls_tuple))

            self.write_partial_csv()

            warn_count = sum(
                1 for r in self._records_by_id.values() if bool(r.validation.warnings)
            )
            return ResumeLoadReport(
                loaded_from_checkpoint=loaded_cp,
                rejected_checkpoint_records=rejected_cp,
                recovered_from_traces=recovered_traces,
                rejected_traces=rejected_traces,
                total_valid_completed=len(self._records_by_id),
                warning_cases=warn_count,
            )

    def write_partial_csv(self) -> Path:
        """Write ordered partial CSV of all completed valid cases atomically."""
        with self._lock:
            rows = [
                self._records_by_id[cid].output_row
                for cid in self.ordered_case_ids
                if cid in self._records_by_id
            ]
            _atomic_write_csv(self.partial_csv_path, rows)
            return self.partial_csv_path

    def write_final_csv_atomic(self, target_csv: Path, store: DataStore) -> Path:
        """Validate completeness and ordering, then atomically write final output CSV."""
        with self._lock:
            missing = [
                cid for cid in self.ordered_case_ids if cid not in self._records_by_id
            ]
            if missing:
                raise RuntimeError(
                    f"Cannot write final CSV: {len(missing)} case(s) incomplete (e.g. {missing[:5]})"
                )
            rows = [self._records_by_id[cid].output_row for cid in self.ordered_case_ids]

        target_csv.parent.mkdir(parents=True, exist_ok=True)
        tmp_path: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="\n",
                dir=target_csv.parent,
                prefix=f".{target_csv.stem}.",
                suffix=".tmp",
                delete=False,
            ) as tmp:
                tmp_path = Path(tmp.name)
                writer = csv.DictWriter(
                    tmp, fieldnames=OUTPUT_CSV_HEADER, lineterminator="\n"
                )
                writer.writeheader()
                for row in rows:
                    writer.writerow(row.to_csv_dict())
                tmp.flush()
                os.fsync(tmp.fileno())

            csv_validation = validate_output_csv(tmp_path, store, self.ordered_case_ids)
            if not csv_validation.is_valid:
                raise RuntimeError(
                    f"Generated CSV failed validation: {'; '.join(csv_validation.errors)}"
                )
            os.replace(tmp_path, target_csv)
        finally:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
        return target_csv

    def get_ordered_results(self) -> list[AgentCaseResult]:
        """Return AgentCaseResult objects in original request order for completed cases."""
        with self._lock:
            out: list[AgentCaseResult] = []
            for cid in self.ordered_case_ids:
                rec = self._records_by_id.get(cid)
                if rec is None:
                    continue
                out.append(
                    AgentCaseResult(
                        case_id=rec.case_id,
                        output_row=rec.output_row,
                        validation=rec.validation,
                        repair_attempts=rec.repair_attempts,
                        trace_path=Path(rec.trace_path) if rec.trace_path else None,
                    )
                )
            return out
