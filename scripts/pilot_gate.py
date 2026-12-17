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
MID_PILOT_SOURCE = "mathwriting"
MID_PILOT_EVAL_LIMIT = 100
MID_PILOT_STOP_EM = 0.45
MID_PILOT_CONTINUE_EM = 0.47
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


def evaluate_mid_pilot(
    pred_dir,
    limit=MID_PILOT_EVAL_LIMIT,
    stop_em=MID_PILOT_STOP_EM,
    continue_em=MID_PILOT_CONTINUE_EM,
    out_json=None,
    pdflatex_bin="pdflatex",
    compile_fn=None,
):
    """Score the optional mid-pilot MathWriting n=100 quick eval (other 3 sets not required).

    Uses a heuristic early-stop rule on n=100 (noisy):
      - EM < 45%: STOP_EARLY (unless a clear upward trend justifies continuing)
      - 45% <= EM < 47%: BORDERLINE (check loss/val trend before spending remaining CU)
      - EM >= 47%: CONTINUE
    """
    pdflatex_available = bool(shutil.which(pdflatex_bin))
    comp_fn = compile_fn or compile_rate

    path = os.path.join(pred_dir, f"{MID_PILOT_SOURCE}.jsonl")
    if not os.path.exists(path):
        raise FileNotFoundError(f"missing prediction file: {path}")
    rows = [json.loads(line) for line in open(path) if line.strip()]
    if limit is not None:
        rows = rows[: int(limit)]
    if not rows:
        raise ValueError(f"empty prediction file: {path}")

    refs = [r["ref"] for r in rows]
    hyps = [r["hyp"] for r in rows]
    metrics = score_pairs(refs, hyps)
    if pdflatex_available:
        cr = comp_fn(hyps)
        metrics["raw_compile_rate"] = cr
    else:
        cr = None
        metrics["raw_compile_rate"] = None

    mw_em = metrics["exact_match"]
    if mw_em < stop_em:
        decision = "STOP_EARLY"
    elif mw_em >= continue_em:
        decision = "CONTINUE"
    else:
        decision = "BORDERLINE"

    report = {
        "mode": "mid-pilot",
        "source": MID_PILOT_SOURCE,
        "n_scored": len(rows),
        "limit": limit,
        "decision": decision,
        "heuristic_note": (
            f"Heuristic on n={len(rows)} MathWriting rows (noisy): "
            f"< {stop_em:.0%} stop early, >= {continue_em:.0%} continue."
        ),
        "thresholds": {
            "stop_early_em": stop_em,
            "continue_em": continue_em,
        },
        "pdflatex_available": pdflatex_available,
        "mathwriting_exact_match": mw_em,
        "raw_compile_rate": cr,
        "metrics": metrics,
    }

    dest = out_json or os.path.join(pred_dir, "mid_pilot_gate.json")
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
    with open(dest, "w") as f:
        json.dump(report, f, indent=2)
    return report


def build_predict_cmd(
    data,
    out,
    adapter=None,
    model=PILOT_MODEL,
    limit=None,
    batch_size=8,
    max_pixels=PILOT_MAX_PIXELS,
    unsloth=True,
    load_in_4bit=True,
    dtype=None,
    sources=REQUIRED_SOURCES,
    mid_pilot=False,
    python_exe=None,
):
    """Build the scripts/predict.py command for the 4B pilot evaluation."""
    if mid_pilot:
        sources = (MID_PILOT_SOURCE,)
    if limit is None:
        limit = MID_PILOT_EVAL_LIMIT if mid_pilot else PILOT_EVAL_LIMIT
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
    sp_score.add_argument("--mid-pilot", action="store_true",
                          help="Score mid-pilot MathWriting n=100 quick eval (other 3 sets not required)")
    sp_score.add_argument("--limit", type=int, default=MID_PILOT_EVAL_LIMIT,
                          help="Row limit for --mid-pilot scoring (default: 100)")

    sp_pred = sub.add_parser("predict", help="Run 4B + adapter predictions on the first 250 test images per source.")
    sp_pred.add_argument("--data", required=True)
    sp_pred.add_argument("--out", required=True)
    sp_pred.add_argument("--adapter", default=None)
    sp_pred.add_argument("--model", default=PILOT_MODEL)
    sp_pred.add_argument("--limit", type=int, default=None)
    sp_pred.add_argument("--batch-size", type=int, default=8)
    sp_pred.add_argument("--max-pixels", type=int, default=PILOT_MAX_PIXELS)
    sp_pred.add_argument("--mid-pilot", action="store_true",
                         help="Mid-pilot quick eval: MathWriting only, n=100")
    sp_pred.add_argument("--sources", nargs="+", default=None, choices=list(REQUIRED_SOURCES),
                         help="Test sources to predict, run one at a time in the given order "
                              "(default: all four, MathWriting first)")
    sp_pred.add_argument("--oom-fallback", action="store_true",
                         help="Use 384x384 max_pixels and batch-size 4")
    sp_pred.add_argument("--no-unsloth", action="store_true")
    sp_pred.add_argument("--no-4bit", action="store_true")
    sp_pred.add_argument("--dtype", default=None, choices=["bf16", "fp32", "fp16"])

    a = ap.parse_args(argv)
    if a.cmd == "score":
        if a.mid_pilot:
            report = evaluate_mid_pilot(
                a.pred_dir,
                limit=a.limit,
                out_json=a.out,
            )
            print(json.dumps(report, indent=2))
            return 0 if report["decision"] != "STOP_EARLY" else 1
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
    limit = a.limit if a.limit is not None else (MID_PILOT_EVAL_LIMIT if a.mid_pilot else PILOT_EVAL_LIMIT)
    # One predict.py call per source: predict.py walks sources in sorted order,
    # so separate calls are what make the requested order (MathWriting first) hold.
    sources = (MID_PILOT_SOURCE,) if a.mid_pilot else tuple(a.sources or REQUIRED_SOURCES)
    for src in sources:
        cmd = build_predict_cmd(
            data=a.data,
            out=a.out,
            adapter=a.adapter,
            model=a.model,
            limit=limit,
            batch_size=batch_size,
            max_pixels=max_pixels,
            unsloth=not a.no_unsloth,
            load_in_4bit=not a.no_4bit,
            dtype=a.dtype,
            sources=(src,),
        )
        subprocess.run(cmd, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
