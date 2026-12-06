#!/usr/bin/env python3
"""v2 pilot gate evaluation and 4B prediction runner.

Score existing predictions against the v2 pilot gate (MathWriting n=250
normalized exact match >= 48.5% AND raw compile rate >= 99% on all 4 test sets):

    python scripts/pilot_gate.py score results/pilot_4b

Run 4B + adapter predictions on the first 250 test images per source (fp16 on T4):

    python scripts/pilot_gate.py predict --data /content/data --out /content/pred-pilot \\
        --adapter /content/ckpt-pilot/adapter
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mathocr.metrics import compile_rate, score_pairs  # noqa: E402

REQUIRED_SOURCES = ("mathwriting", "crohme2019", "crohme2023", "im2latex")
EM_THRESHOLD = 0.485
COMPILE_THRESHOLD = 0.99
PILOT_EVAL_LIMIT = 250
PILOT_MODEL = "unsloth/Qwen3-VL-4B-Instruct-unsloth-bnb-4bit"
PILOT_MAX_PIXELS = 448 * 448
PILOT_OOM_MAX_PIXELS = 384 * 384


def evaluate_gate(
    pred_dir,
    em_threshold=EM_THRESHOLD,
    compile_threshold=COMPILE_THRESHOLD,
    sources=REQUIRED_SOURCES,
    out_json=None,
    pdflatex_bin="pdflatex",
    compile_fn=None,
):
    """Evaluate pilot predictions against the gate and write a JSON report."""
    pdflatex_available = bool(shutil.which(pdflatex_bin))
    comp_fn = compile_fn or compile_rate

    failures = []
    if not pdflatex_available:
        failures.append(
            f"{pdflatex_bin} is unavailable; cannot verify raw compile rate (refusing to report PASS)"
        )

    per_source = {}
    raw_compile_rates = {}
    for src in sources:
        path = os.path.join(pred_dir, f"{src}.jsonl")
        if not os.path.exists(path):
            failures.append(f"missing prediction file: {src}.jsonl")
            raw_compile_rates[src] = None
            continue
        rows = [json.loads(line) for line in open(path) if line.strip()]
        if not rows:
            failures.append(f"empty prediction file: {src}.jsonl")
            raw_compile_rates[src] = None
            continue
        refs = [r["ref"] for r in rows]
        hyps = [r["hyp"] for r in rows]
        metrics = score_pairs(refs, hyps)
        if pdflatex_available:
            cr = comp_fn(hyps)
            metrics["raw_compile_rate"] = cr
            raw_compile_rates[src] = cr
            if cr < compile_threshold:
                failures.append(
                    f"{src} raw compile rate {cr:.4f} < {compile_threshold:.4f}"
                )
        else:
            metrics["raw_compile_rate"] = None
            raw_compile_rates[src] = None
        per_source[src] = metrics

    mw_em = per_source["mathwriting"]["exact_match"] if "mathwriting" in per_source else None
    if mw_em is None:
        failures.append("mathwriting exact match unavailable")
    elif mw_em < em_threshold:
        failures.append(
            f"mathwriting exact match {mw_em:.4f} < {em_threshold:.4f}"
        )

    passed = len(failures) == 0
    report = {
        "verdict": "PASS" if passed else "FAIL",
        "passed": passed,
        "pdflatex_available": pdflatex_available,
        "thresholds": {
            "mathwriting_exact_match": em_threshold,
            "raw_compile_rate": compile_threshold,
        },
        "mathwriting_exact_match": mw_em,
        "raw_compile_rates": raw_compile_rates,
        "sources": per_source,
        "failures": failures,
    }

    dest = out_json or os.path.join(pred_dir, "pilot_gate.json")
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
    with open(dest, "w") as f:
        json.dump(report, f, indent=2)
    return report


def build_predict_cmd(
    data,
    out,
    adapter=None,
    model=PILOT_MODEL,
    limit=PILOT_EVAL_LIMIT,
    batch_size=8,
    max_pixels=PILOT_MAX_PIXELS,
    unsloth=True,
    load_in_4bit=True,
    dtype=None,
    sources=REQUIRED_SOURCES,
    python_exe=None,
):
    """Build the scripts/predict.py command for the 4B pilot evaluation."""
    predict_py = os.path.join(os.path.dirname(os.path.abspath(__file__)), "predict.py")
    cmd = [
        python_exe or sys.executable,
        predict_py,
        "--data", str(data),
        "--out", str(out),
        "--model", str(model),
        "--limit", str(limit),
        "--batch-size", str(batch_size),
        "--sources", *list(sources),
    ]
    if adapter:
        cmd += ["--adapter", str(adapter)]
    if unsloth:
        cmd.append("--unsloth")
    if load_in_4bit:
        cmd.append("--load-in-4bit")
    if max_pixels is not None:
        cmd += ["--max-pixels", str(max_pixels)]
    if dtype:
        cmd += ["--dtype", str(dtype)]
    return cmd


def main(argv=None):
    ap = argparse.ArgumentParser(description="v2 pilot gate evaluator and 4B prediction runner.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp_score = sub.add_parser("score", help="Score prediction JSONLs against the v2 pilot gate.")
    sp_score.add_argument("pred_dir", help="Directory containing <source>.jsonl prediction files")
    sp_score.add_argument("--out", default=None, help="Output JSON path (default: <pred_dir>/pilot_gate.json)")
    sp_score.add_argument("--em-threshold", type=float, default=EM_THRESHOLD)
    sp_score.add_argument("--compile-threshold", type=float, default=COMPILE_THRESHOLD)

    sp_pred = sub.add_parser("predict", help="Run 4B + adapter predictions on the first 250 test images per source.")
    sp_pred.add_argument("--data", required=True)
    sp_pred.add_argument("--out", required=True)
    sp_pred.add_argument("--adapter", default=None)
    sp_pred.add_argument("--model", default=PILOT_MODEL)
    sp_pred.add_argument("--limit", type=int, default=PILOT_EVAL_LIMIT)
    sp_pred.add_argument("--batch-size", type=int, default=8)
    sp_pred.add_argument("--max-pixels", type=int, default=PILOT_MAX_PIXELS)
    sp_pred.add_argument("--oom-fallback", action="store_true",
                         help="Use 384x384 max_pixels and batch-size 4")
    sp_pred.add_argument("--no-unsloth", action="store_true")
    sp_pred.add_argument("--no-4bit", action="store_true")
    sp_pred.add_argument("--dtype", default=None, choices=["bf16", "fp32", "fp16"])

    a = ap.parse_args(argv)
    if a.cmd == "score":
        report = evaluate_gate(
            a.pred_dir,
            em_threshold=a.em_threshold,
            compile_threshold=a.compile_threshold,
            out_json=a.out,
        )
        print(json.dumps(report, indent=2))
        if not report["pdflatex_available"]:
            print("ERROR: pdflatex is unavailable; cannot verify compile gate.", file=sys.stderr)
        return 0 if report["passed"] else 1

    max_pixels = PILOT_OOM_MAX_PIXELS if a.oom_fallback else a.max_pixels
    batch_size = min(a.batch_size, 4) if a.oom_fallback else a.batch_size
    cmd = build_predict_cmd(
        data=a.data,
        out=a.out,
        adapter=a.adapter,
        model=a.model,
        limit=a.limit,
        batch_size=batch_size,
        max_pixels=max_pixels,
        unsloth=not a.no_unsloth,
        load_in_4bit=not a.no_4bit,
        dtype=a.dtype,
    )
    subprocess.run(cmd, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
