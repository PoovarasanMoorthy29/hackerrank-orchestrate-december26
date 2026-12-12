"""CLI entry point for the Phase 7 Independent Evaluation Framework."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from evaluation.evaluator import (
    EvaluationReport,
    evaluate_csv,
    write_evaluation_markdown,
)
from src.config import get_config


def run_evaluation(
    mode: str = "sample",
    csv_path: Optional[Path] = None,
    output_path: Optional[Path] = None,
    traces_dir: Optional[Path] = None,
    case_ids: Optional[list[str]] = None,
    limit: Optional[int] = None,
) -> tuple[EvaluationReport, Path]:
    """Run independent three-pillar evaluation and write evaluation.md."""
    cfg = get_config(validate=True)
    target_csv = csv_path or (
        cfg.sample_output_csv if mode == "sample" else cfg.output_csv
    )
    target_md = output_path or cfg.evaluation_md
    active_traces = traces_dir if traces_dir is not None else (
        cfg.traces_dir if cfg.traces_dir.is_dir() else None
    )

    report = evaluate_csv(
        csv_path=target_csv,
        mode=mode,
        case_ids=case_ids,
        limit=limit,
        traces_dir=active_traces,
        config=cfg,
    )
    written = write_evaluation_markdown(report, target_md)
    return report, written


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run independent three-pillar evaluator on output CSV."
    )
    parser.add_argument(
        "--mode",
        choices=("sample", "scored"),
        default="sample",
        help="Dataset request split to evaluate against (default: sample).",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Path to CSV output to evaluate (defaults to sample_output.csv in sample mode or output.csv in scored mode).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Markdown evaluation report path (default: code/evaluation/evaluation.md).",
    )
    parser.add_argument(
        "--traces-dir",
        type=Path,
        default=None,
        help="Optional directory of per-case JSON traces (default: code/traces if present).",
    )
    parser.add_argument(
        "--case-id",
        action="append",
        dest="case_ids",
        default=None,
        help="Evaluate only specific case_id(s); repeatable.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Evaluate only the first N requests.",
    )
    parser.add_argument(
        "--no-traces",
        action="store_true",
        help="Do not load traces from code/traces.",
    )
    parser.add_argument(
        "--fail-on-error",
        action="store_true",
        help="Exit non-zero if any case has FAIL or CSV structural errors.",
    )
    args = parser.parse_args(argv)

    cfg = get_config(validate=True)
    traces = None if args.no_traces else args.traces_dir
    if args.no_traces:
        # Pass an empty non-existent sentinel? Simply handle explicitly below.
        target_csv = args.csv or (
            cfg.sample_output_csv if args.mode == "sample" else cfg.output_csv
        )
        target_md = args.output or cfg.evaluation_md
        report = evaluate_csv(
            csv_path=target_csv,
            mode=args.mode,
            case_ids=args.case_ids,
            limit=args.limit,
            traces_dir=None,
            config=cfg,
        )
        out_md = write_evaluation_markdown(report, target_md)
    else:
        report, out_md = run_evaluation(
            mode=args.mode,
            csv_path=args.csv,
            output_path=args.output,
            traces_dir=traces,
            case_ids=args.case_ids,
            limit=args.limit,
        )

    print(
        f"Evaluated {report.evaluated_cases}/{report.expected_cases} case(s) "
        f"[Overall: PASS={report.overall_counts.pass_count}, "
        f"WARN={report.overall_counts.warn_count}, FAIL={report.overall_counts.fail_count}] "
        f"-> {out_md}"
    )
    if args.fail_on_error and (
        report.overall_counts.fail_count > 0 or report.csv_structural_errors
    ):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
