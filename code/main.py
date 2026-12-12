"""CLI entry point for generating campaign plans and usage reports."""

from __future__ import annotations

import argparse
import shlex
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Optional

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from src.agent import (
    AgentCaseResult,
    CampaignAgent,
    GeminiAuthenticationError,
    GeminiDailyQuotaError,
)
from src.checkpoint import CheckpointStore
from src.config import get_config
from src.data_store import DataStore
from src.telemetry import sanitize_text


def build_resume_command(
    *,
    mode: str = "scored",
    model: Optional[str] = None,
    complex_model: Optional[str] = None,
    vision_model: Optional[str] = None,
    workers: int = 1,
    output_path: Optional[Path] = None,
    usage_report_path: Optional[Path] = None,
    checkpoint_path: Optional[Path] = None,
    limit: Optional[int] = None,
    case_ids: Optional[list[str]] = None,
    use_media_cache: bool = True,
) -> str:
    """Construct the exact CLI command required to resume this run."""
    parts = [
        "PYTHONPATH=code",
        ".venv/bin/python",
        "-u",
        "code/main.py",
        "--mode",
        mode,
    ]
    if model:
        parts.extend(["--model", model])
    if complex_model:
        parts.extend(["--complex-model", complex_model])
    if vision_model:
        parts.extend(["--vision-model", vision_model])
    parts.extend(["--workers", str(workers)])
    if output_path is not None:
        parts.extend(["--output", str(output_path)])
    if usage_report_path is not None:
        parts.extend(["--usage-report", str(usage_report_path)])
    if checkpoint_path is not None:
        parts.extend(["--checkpoint", str(checkpoint_path)])
    if limit is not None:
        parts.extend(["--limit", str(limit)])
    if case_ids:
        for cid in case_ids:
            parts.extend(["--case-id", cid])
    if not use_media_cache:
        parts.append("--no-cache")
    parts.append("--resume")
    return " ".join(parts[0:1] + [shlex.quote(p) if i >= 4 else p for i, p in enumerate(parts[1:], start=1)])


class _ProgressTracker:
    """Thread-safe progress reporter with per-case timing and >30s heartbeat notifications."""

    def __init__(
        self,
        total: int,
        initial_completed: int = 0,
        initial_ok: int = 0,
        initial_warn: int = 0,
        heartbeat_interval_sec: float = 30.0,
    ) -> None:
        self.total = total
        self._lock = threading.Lock()
        self._completed = initial_completed
        self._ok = initial_ok
        self._warn = initial_warn
        self._fail = 0
        self._started_seq = initial_completed
        self._heartbeat_interval_sec = heartbeat_interval_sec
        self._active: dict[str, tuple[float, float]] = {}

    def emit(self, message: str) -> None:
        safe = sanitize_text(message)
        with self._lock:
            print(safe, flush=True)

    def _stats_snapshot_locked(self) -> tuple[int, int, int, int, int, float]:
        remaining = max(0, self.total - self._completed)
        pct = (100.0 * self._completed / self.total) if self.total > 0 else 100.0
        return (
            self._completed,
            remaining,
            self._ok,
            self._warn,
            self._fail,
            pct,
        )

    def snapshot(self) -> tuple[int, int, int, int, int, float]:
        with self._lock:
            return self._stats_snapshot_locked()

    def log_init(self, mode: str, max_workers: int) -> None:
        with self._lock:
            comp, rem, ok, warn, fail, pct = self._stats_snapshot_locked()
            print(
                f"[INIT] mode={mode} | total={self.total} | completed={comp} | "
                f"remaining={rem} | ok={ok} warn={warn} fail={fail} | "
                f"{pct:.1f}% | workers={max_workers}",
                flush=True,
            )

    def on_start(self, case_id: str) -> float:
        now = time.monotonic()
        with self._lock:
            self._started_seq += 1
            seq = min(self._started_seq, self.total) if self.total > 0 else self._started_seq
            self._active[case_id] = (now, now)
            comp, rem, ok, warn, fail, pct = self._stats_snapshot_locked()
            print(
                f"[{seq}/{self.total}] START {case_id} | completed={comp} remaining={rem} | "
                f"ok={ok} warn={warn} fail={fail} | {pct:.1f}%",
                flush=True,
            )
        return now

    def on_success(
        self,
        case_id: str,
        start_time: float,
        warnings: tuple[str, ...] = (),
    ) -> None:
        duration = max(0.0, time.monotonic() - start_time)
        with self._lock:
            self._active.pop(case_id, None)
            self._completed += 1
            if warnings:
                self._warn += 1
                status_label = f"WARN({len(warnings)})"
            else:
                self._ok += 1
                status_label = "OK"
            comp, rem, ok, warn, fail, pct = self._stats_snapshot_locked()
            print(
                f"[{comp}/{self.total}] COMPLETED {case_id} | {duration:.1f} seconds | "
                f"status={status_label} | completed={comp} remaining={rem} | "
                f"ok={ok} warn={warn} fail={fail} | {pct:.1f}%",
                flush=True,
            )

    def on_failure(
        self,
        case_id: str,
        start_time: float,
        reason: str,
    ) -> None:
        duration = max(0.0, time.monotonic() - start_time)
        safe_reason = sanitize_text(reason)
        with self._lock:
            self._active.pop(case_id, None)
            self._fail += 1
            comp, rem, ok, warn, fail, pct = self._stats_snapshot_locked()
            print(
                f"[{comp}/{self.total}] FAILED {case_id} | {duration:.1f} seconds | "
                f"completed={comp} remaining={rem} | ok={ok} warn={warn} fail={fail} | "
                f"{pct:.1f}% | reason={safe_reason}",
                flush=True,
            )

    def clear_active(self, case_id: str) -> None:
        with self._lock:
            self._active.pop(case_id, None)

    def emit_heartbeats_if_due(self) -> None:
        now = time.monotonic()
        with self._lock:
            for cid, (start_ts, last_hb_ts) in list(self._active.items()):
                elapsed = now - start_ts
                since_hb = now - last_hb_ts
                if elapsed >= self._heartbeat_interval_sec and since_hb >= self._heartbeat_interval_sec:
                    self._active[cid] = (start_ts, now)
                    comp, rem, ok, warn, fail, pct = self._stats_snapshot_locked()
                    print(
                        f"[HEARTBEAT] {cid} still running ({elapsed:.1f}s elapsed) | "
                        f"completed={comp}/{self.total} remaining={rem} | "
                        f"ok={ok} warn={warn} fail={fail} | {pct:.1f}%",
                        flush=True,
                    )


def _default_checkpoint_path(
    mode: str,
    output_path: Optional[Path],
    code_dir: Path,
) -> Path:
    if output_path is not None:
        return output_path.with_name(f"{output_path.stem}.checkpoint.jsonl")
    return code_dir / ".cache" / f"{mode}_checkpoint.jsonl"


def _default_partial_csv_path(target_csv: Path) -> Path:
    return target_csv.with_name(f"{target_csv.stem}.partial{target_csv.suffix}")


def run_pipeline(
    mode: str = "scored",
    output_path: Optional[Path] = None,
    usage_report_path: Optional[Path] = None,
    limit: Optional[int] = None,
    case_ids: Optional[list[str]] = None,
    workers: int = 6,
    model: Optional[str] = None,
    complex_model: Optional[str] = None,
    vision_model: Optional[str] = None,
    use_media_cache: bool = True,
    agent: Optional[CampaignAgent] = None,
    resume: bool = False,
    checkpoint_path: Optional[Path] = None,
    traces_dir: Optional[Path] = None,
    heartbeat_interval_sec: float = 30.0,
) -> tuple[Path, list[AgentCaseResult]]:
    """Run the campaign agent with progress visibility, JSONL checkpointing, and resume support."""
    cfg = get_config(validate=True)
    store = agent.store if agent is not None else DataStore.from_config(cfg)
    active_agent = agent or CampaignAgent.from_env(
        store=store,
        config=cfg,
        model=model,
        complex_model=complex_model,
        vision_model=vision_model,
        use_media_cache=use_media_cache,
    )

    if mode == "sample":
        requests = store.get_sample_requests()
        default_out = cfg.code_dir / "sample_output_run.csv"
    elif mode == "scored":
        requests = store.get_scored_requests()
        default_out = cfg.output_csv
    else:
        raise ValueError(f"Unsupported mode: {mode!r}")

    if case_ids:
        target_set = set(case_ids)
        requests = [r for r in requests if r.case_id in target_set]
        if len(requests) != len(target_set):
            found = {r.case_id for r in requests}
            missing = sorted(target_set - found)
            raise KeyError(f"Unknown case_id(s) for mode={mode}: {missing}")

    if limit is not None:
        requests = requests[:limit]

    target_csv = output_path or default_out
    target_csv.parent.mkdir(parents=True, exist_ok=True)
    partial_csv_path = _default_partial_csv_path(target_csv)
    cp_path = checkpoint_path or _default_checkpoint_path(mode, output_path, cfg.code_dir)
    active_traces_dir = traces_dir if traces_dir is not None else active_agent.traces_dir

    ordered_ids = [r.case_id for r in requests]
    cp_store = CheckpointStore(
        checkpoint_path=cp_path,
        partial_csv_path=partial_csv_path,
        ordered_case_ids=ordered_ids,
    )

    initial_completed = 0
    initial_ok = 0
    initial_warn = 0

    if resume:
        load_report = cp_store.load_and_recover(
            store=store,
            traces_dir=active_traces_dir,
            telemetry=active_agent.telemetry,
        )
        initial_completed = load_report.total_valid_completed
        initial_warn = load_report.warning_cases
        initial_ok = max(0, initial_completed - initial_warn)
        remaining_ids = [
            cid for cid in ordered_ids if cid not in cp_store.completed_ids
        ]
        print(
            sanitize_text(
                f"[RESUME] checkpoint_loaded={load_report.loaded_from_checkpoint} "
                f"(rejected={load_report.rejected_checkpoint_records}) | "
                f"trace_recovered={load_report.recovered_from_traces} "
                f"(rejected={load_report.rejected_traces}) | "
                f"completed={initial_completed}/{len(ordered_ids)} | "
                f"remaining={len(remaining_ids)}"
            ),
            flush=True,
        )
    else:
        cp_store.initialize_fresh()
        remaining_ids = list(ordered_ids)

    max_workers = max(1, min(workers, len(remaining_ids) or 1))
    tracker = _ProgressTracker(
        total=len(ordered_ids),
        initial_completed=initial_completed,
        initial_ok=initial_ok,
        initial_warn=initial_warn,
        heartbeat_interval_sec=heartbeat_interval_sec,
    )
    tracker.log_init(mode=mode, max_workers=max_workers)

    resume_cmd = build_resume_command(
        mode=mode,
        model=model,
        complex_model=complex_model,
        vision_model=vision_model,
        workers=workers,
        output_path=output_path,
        usage_report_path=usage_report_path,
        checkpoint_path=checkpoint_path,
        limit=limit,
        case_ids=case_ids,
        use_media_cache=use_media_cache,
    )

    hb_stop = threading.Event()
    poll_interval = min(2.0, max(0.02, heartbeat_interval_sec / 2.0))

    def _heartbeat_loop() -> None:
        while not hb_stop.wait(poll_interval):
            tracker.emit_heartbeats_if_due()

    hb_thread = threading.Thread(target=_heartbeat_loop, name="progress-heartbeat", daemon=True)
    hb_thread.start()

    fatal_exc: Optional[Exception] = None
    interrupted = False

    def _handle_finished_case(cid: str, start_ts: float, res: AgentCaseResult) -> None:
        if res.validation.is_valid:
            calls = active_agent.telemetry.get_calls(cid)
            cp_store.save_case_result(res, llm_calls=calls, write_partial=True)
            tracker.on_success(cid, start_ts, warnings=res.validation.warnings)
        else:
            tracker.on_failure(
                cid,
                start_ts,
                "; ".join(res.validation.errors) or "Validation failed",
            )

    try:
        if max_workers == 1:
            for cid in remaining_ids:
                start_ts = tracker.on_start(cid)
                try:
                    res = active_agent.run_case(cid)
                except KeyboardInterrupt:
                    tracker.clear_active(cid)
                    interrupted = True
                    break
                except (GeminiDailyQuotaError, GeminiAuthenticationError) as exc:
                    tracker.on_failure(cid, start_ts, f"{type(exc).__name__}: {exc}")
                    fatal_exc = exc
                    break
                except Exception as exc:
                    tracker.on_failure(cid, start_ts, f"{type(exc).__name__}: {exc}")
                    continue
                _handle_finished_case(cid, start_ts, res)
        else:
            abort_event = threading.Event()
            pending_iter = iter(remaining_ids)
            in_flight: dict[Future[AgentCaseResult], tuple[str, float]] = {}
            pool = ThreadPoolExecutor(max_workers=max_workers)
            try:
                def _fill_pool() -> None:
                    while len(in_flight) < max_workers and not abort_event.is_set():
                        try:
                            next_cid = next(pending_iter)
                        except StopIteration:
                            break
                        st = tracker.on_start(next_cid)
                        fut = pool.submit(active_agent.run_case, next_cid)
                        in_flight[fut] = (next_cid, st)

                _fill_pool()
                while in_flight:
                    done, _ = wait(
                        set(in_flight.keys()),
                        timeout=0.5,
                        return_when=FIRST_COMPLETED,
                    )
                    for fut in done:
                        cid, start_ts = in_flight.pop(fut)
                        try:
                            res = fut.result()
                        except (GeminiDailyQuotaError, GeminiAuthenticationError) as exc:
                            tracker.on_failure(cid, start_ts, f"{type(exc).__name__}: {exc}")
                            if fatal_exc is None:
                                fatal_exc = exc
                            abort_event.set()
                            continue
                        except Exception as exc:
                            tracker.on_failure(cid, start_ts, f"{type(exc).__name__}: {exc}")
                            continue
                        _handle_finished_case(cid, start_ts, res)
                    if not abort_event.is_set():
                        _fill_pool()
            except KeyboardInterrupt:
                interrupted = True
                abort_event.set()
                for fut, (cid, start_ts) in list(in_flight.items()):
                    if fut.done() and not fut.cancelled():
                        try:
                            res = fut.result()
                            _handle_finished_case(cid, start_ts, res)
                        except Exception:
                            tracker.clear_active(cid)
                    else:
                        fut.cancel()
                        tracker.clear_active(cid)
                pool.shutdown(wait=False, cancel_futures=True)
            else:
                pool.shutdown(wait=True)
    finally:
        hb_stop.set()
        hb_thread.join(timeout=5.0)
        cp_store.write_partial_csv()

    comp, rem, ok, warn, fail, pct = tracker.snapshot()

    if interrupted:
        tracker.emit(
            f"[INTERRUPTED] Ctrl+C received. Saved {comp}/{len(ordered_ids)} completed case(s) "
            f"({pct:.1f}%) to {cp_path} and {partial_csv_path}. Remaining: {rem}."
        )
        tracker.emit(f"Resume with: {resume_cmd}")
        raise KeyboardInterrupt

    if fatal_exc is not None:
        tracker.emit(
            f"[FATAL] Stopped scheduling new cases due to {type(fatal_exc).__name__}: {fatal_exc}"
        )
        tracker.emit(
            f"Preserved {comp}/{len(ordered_ids)} completed case(s) ({pct:.1f}%) in "
            f"{cp_path} and {partial_csv_path}. Remaining: {rem}."
        )
        tracker.emit(f"Resume later with: {resume_cmd}")
        raise fatal_exc

    if cp_store.completed_count < len(ordered_ids):
        tracker.emit(
            f"[INCOMPLETE] Completed {comp}/{len(ordered_ids)} valid case(s) ({pct:.1f}%) | "
            f"ok={ok} warn={warn} fail={fail} remaining={rem}. Final {target_csv} was NOT written."
        )
        tracker.emit(f"Partial results saved in {partial_csv_path}. Resume with: {resume_cmd}")
        raise RuntimeError(
            f"Run incomplete: {comp}/{len(ordered_ids)} cases completed, {fail} failed, {rem} remaining."
        )

    cp_store.write_final_csv_atomic(target_csv, store)

    usage_path = usage_report_path or cfg.usage_report_md
    active_agent.telemetry.write_usage_report(
        path=usage_path,
        num_requests=len(ordered_ids),
        run_label=mode,
    )

    tracker.emit(
        f"[DONE] Completed {comp}/{len(ordered_ids)} case(s) (100.0%) | "
        f"ok={ok} warn={warn} fail={fail} -> {target_csv}"
    )
    return target_csv, cp_store.get_ordered_results()


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the HackerRank Orchestrate December 2026 campaign agent."
    )
    parser.add_argument(
        "--mode",
        choices=["scored", "sample"],
        default="scored",
        help="Dataset split to process (default: scored -> root output.csv).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional custom output CSV path.",
    )
    parser.add_argument(
        "--usage-report",
        type=Path,
        default=None,
        help="Optional custom usage report markdown path.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Optional custom JSONL checkpoint file path.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing checkpoint JSONL and valid traces.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of requests to run.",
    )
    parser.add_argument(
        "--case-id",
        action="append",
        dest="case_ids",
        default=None,
        help="Specific case_id to process (repeatable).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=6,
        help="Number of concurrent worker threads (default: 6).",
    )
    parser.add_argument("--model", type=str, default=None, help="Primary synthesis model.")
    parser.add_argument(
        "--complex-model", type=str, default=None, help="Model for complex cases."
    )
    parser.add_argument(
        "--vision-model", type=str, default=None, help="Model for multimodal vision."
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable persistent disk cache for media vision calls.",
    )
    args = parser.parse_args(argv)

    try:
        out_csv, results = run_pipeline(
            mode=args.mode,
            output_path=args.output,
            usage_report_path=args.usage_report,
            limit=args.limit,
            case_ids=args.case_ids,
            workers=args.workers,
            model=args.model,
            complex_model=args.complex_model,
            vision_model=args.vision_model,
            use_media_cache=not args.no_cache,
            resume=args.resume,
            checkpoint_path=args.checkpoint,
        )
    except KeyboardInterrupt:
        return 130
    except (GeminiDailyQuotaError, GeminiAuthenticationError):
        return 1
    except RuntimeError as exc:
        print(sanitize_text(f"[ERROR] {exc}"), flush=True)
        return 1

    invalid = [r.case_id for r in results if not r.validation.is_valid]
    print(
        f"Completed {len(results)} case(s) in mode={args.mode} -> {out_csv} "
        f"(invalid={len(invalid)})",
        flush=True,
    )
    return 1 if invalid else 0


if __name__ == "__main__":
    raise SystemExit(main())
