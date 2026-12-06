#!/usr/bin/env python3
"""Cluster v1 Math-OCR evaluation failures (deterministic rules + optional Gemini 4 residual).

Usage:
    # Step 1 only (deterministic, no API):
    python scripts/cluster_errors.py

    # Step 2 dry-run (estimates residual tokens & USD, no API calls):
    python scripts/cluster_errors.py --gemini --dry-run

    # Step 2 live run on residual `other_unlabelled` items (hard $1.00 cap):
    python scripts/cluster_errors.py --gemini --max-usd 1.00
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from mathocr.error_clusters import (  # noqa: E402
    CLUSTERS,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_MAX_USD,
    DEFAULT_SOURCES,
    cluster_failures,
    has_gemini_api_key,
    label_residual_with_gemini,
    load_failures,
    render_markdown_report,
    summarize_clusters,
)
from mathocr.gemini import ALLOWED_MODELS, assert_not_under_data, validate_model  # noqa: E402


def _write_outputs(
    report: dict[str, Any],
    json_out: Path,
    md_out: Path,
) -> None:
    json_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_out.write_text(render_markdown_report(report), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Cluster v1 Math-OCR eval failures with deterministic rules and optional Gemini 4 residual labelling."
    )
    ap.add_argument("--pred-dir", default="results/finetuned_final", help="Directory containing <source>.jsonl files.")
    ap.add_argument("--json-out", default="results/v1_error_clusters.json", help="Path for machine-readable JSON output.")
    ap.add_argument("--md-out", default="results/v1_error_clusters.md", help="Path for Markdown report output.")
    ap.add_argument("--workers", type=int, default=8, help="Parallel workers for pdflatex compile checks.")
    ap.add_argument("--no-pdflatex", action="store_true", help="Force brace/environment balance fallback instead of pdflatex.")
    ap.add_argument("--gemini", action="store_true", help="Run Step 2 Gemini 4 labelling on residual `other_unlabelled` items.")
    ap.add_argument(
        "--model",
        default=DEFAULT_GEMINI_MODEL,
        choices=list(ALLOWED_MODELS),
        help="Gemini 4 model for Step 2 (default: gemini-4-hydrogen).",
    )
    ap.add_argument("--max-usd", type=float, default=DEFAULT_MAX_USD, help="Hard USD budget cap for Step 2 (default: 1.00).")
    ap.add_argument("--dry-run", action="store_true", help="Print residual count and estimated cost without calling Gemini.")
    ap.add_argument("--ledger", default=None, help="Optional JSONL cost ledger path for Step 2.")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    validate_model(args.model)
    if args.max_usd <= 0:
        raise ValueError("--max-usd must be positive.")

    json_out = assert_not_under_data(args.json_out)
    md_out = assert_not_under_data(args.md_out)
    ledger_path = assert_not_under_data(args.ledger) if args.ledger else None

    failures, source_stats = load_failures(args.pred_dir, sources=DEFAULT_SOURCES)
    use_pdflatex = False if args.no_pdflatex else None
    records, compile_method = cluster_failures(
        failures,
        use_pdflatex=use_pdflatex,
        workers=args.workers,
    )

    residual_count = sum(1 for r in records if r["cluster"] == "other_unlabelled")
    gemini_usage: dict[str, Any] = {
        "model": args.model,
        "max_usd": float(args.max_usd),
        "input_tokens": 0,
        "output_tokens": 0,
        "thinking_tokens": 0,
        "billed_output_tokens": 0,
        "usd": 0.0,
        "items_total_residual": residual_count,
        "items_labelled": 0,
        "dry_run": bool(args.dry_run),
        "budget_stopped": False,
        "skipped_reason": "Step 2 not requested (--gemini not set)",
    }

    if args.gemini or args.dry_run:
        def _save_partial(cur_records: list[dict[str, Any]], cur_usage: dict[str, Any]) -> None:
            partial_report = summarize_clusters(
                cur_records,
                source_stats,
                compile_method=compile_method,
                gemini_usage=cur_usage,
                sources=DEFAULT_SOURCES,
            )
            _write_outputs(partial_report, json_out, md_out)

        gemini_usage = label_residual_with_gemini(
            records,
            model=args.model,
            max_usd=args.max_usd,
            dry_run=args.dry_run,
            ledger_path=ledger_path,
            on_update=None if args.dry_run else _save_partial,
        )

        if args.dry_run:
            est = gemini_usage["estimate"]
            print(
                f"[dry-run] residual_items={est['item_count']} model={est['model']} "
                f"est_input_tokens={est['est_input_tokens']} "
                f"est_billed_output_tokens={est['est_billed_output_tokens']} "
                f"est_usd=${est['est_usd']:.6f} cap=${args.max_usd:.2f} "
                f"api_key_present={has_gemini_api_key()}"
            )
            return 0

    report = summarize_clusters(
        records,
        source_stats,
        compile_method=compile_method,
        gemini_usage=gemini_usage,
        sources=DEFAULT_SOURCES,
    )
    _write_outputs(report, json_out, md_out)

    overall = report["counts"]["overall"]
    summary_parts = [f"{c}={overall.get(c, 0)}" for c in CLUSTERS]
    print(f"Total failures: {report['total_failures']} ({', '.join(summary_parts)})")
    print(
        f"Gemini Step 2: labelled={gemini_usage['items_labelled']}/{gemini_usage['items_total_residual']} "
        f"usd=${gemini_usage['usd']:.6f} skipped={gemini_usage.get('skipped_reason')}"
    )
    print(f"Wrote {json_out} and {md_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
