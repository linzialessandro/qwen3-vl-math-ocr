"""Deterministic + optional Gemini-4 clustering of v1 Math-OCR evaluation failures.

A failure is any sample where ``mathocr.normalize.normalize(ref) != normalize(hyp)``
(the exact same criterion used by ``mathocr.metrics.score_pairs``).

Each failure receives ONE primary cluster from ``CLUSTERS`` according to the
documented ordered rule list (``RULE_ORDER``), plus a list of secondary tags.
Only items remaining in ``other_unlabelled`` are eligible for optional Step 2
text-only Gemini 4 labelling under a hard USD budget cap.
"""
from __future__ import annotations

import json
import os
import re
import shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

from rapidfuzz.distance import Levenshtein

from .gemini import (
    ALLOWED_MODELS,
    BudgetExceededError,
    CostMeter,
    DEFAULT_EST_THINKING_TOKENS,
    GeminiClient,
    calculate_cost_usd,
    estimate_call_tokens,
    validate_model,
)
from .metrics import compiles, score_pairs
from .normalize import ARG_COMMANDS, normalize, strip_wrappers
from .postprocess import repair

DEFAULT_SOURCES: tuple[str, ...] = (
    "crohme2019",
    "crohme2023",
    "im2latex",
    "mathwriting",
)

CLUSTERS: tuple[str, ...] = (
    "non_compiling",
    "normalization_only",
    "truncation_or_runaway",
    "case_or_script",
    "symbol_confusion",
    "structure",
    "other_unlabelled",
)

RULE_ORDER: tuple[tuple[str, str], ...] = (
    (
        "non_compiling",
        "Hypothesis fails pdflatex compilation (or brace/environment balance fallback when pdflatex is unavailable), including spaced environment names.",
    ),
    (
        "normalization_only",
        "Equal after looser normalization (recursive arg bracing, bare-brace cleanup, spelled-out operator names like sin/\\sin, '/\\prime, \\cdot\\cdot\\cdot/\\ldots, ||/\\|, sub/sup order, trailing punctuation) or after postprocess.repair.",
    ),
    (
        "truncation_or_runaway",
        "Hypothesis is empty, severely truncated (<=40% of ref length for len(ref)>=6 or prefix missing >=3 tokens), runaway (>=max(2*len(ref)+6, 20) or >=256 tokens), or has a repeated n-gram loop absent in ref.",
    ),
    (
        "case_or_script",
        "All token edits are pure substitutions of ASCII case pairs (e.g. C/c, K/k) or lookalike glyph pairs (1/l/I/|, 0/O/o), with no structural tokens changed.",
    ),
    (
        "symbol_confusion",
        "No structural tokens changed, and either token-level edit distance is 1-2 or all edits are substitutions over at most 2 distinct single-symbol confusion pairs.",
    ),
    (
        "structure",
        "Structural token sequence differs (^, _, braces, \\frac, \\sqrt, matrices, big operators, accents, brackets), a structural token is edited, or tokens move across brace-group depth.",
    ),
    (
        "other_unlabelled",
        "Residual multi-error or complex mismatches not captured by the deterministic rules above.",
    ),
)

DEFAULT_GEMINI_MODEL = "gemini-4-hydrogen"
DEFAULT_MAX_USD = 1.00
DEFAULT_EST_VISIBLE_OUTPUT_TOKENS = 80

STRUCTURAL_TOKENS: frozenset[str] = frozenset({
    "^", "_", "{", "}", "\\frac", "\\sqrt", "\\binom", "\\begin", "\\end",
    "&", "\\\\", "\\sum", "\\int", "\\oint", "\\iint", "\\iiint", "\\prod",
    "\\coprod", "\\bigcup", "\\bigcap", "\\bigoplus", "\\bigotimes",
    "\\lim", "\\limsup", "\\liminf", "\\overset", "\\underset", "\\stackrel",
    "\\overline", "\\underline", "\\hat", "\\tilde", "\\vec", "\\dot", "\\ddot",
    "\\breve", "\\check", "\\acute", "\\grave", "\\underbrace", "\\overbrace",
    "(", ")", "[", "]", "\\{", "\\}", "\\langle", "\\rangle",
    "\\lfloor", "\\rfloor", "\\lceil", "\\rceil",
})

# Operator names ordered longest-first so e.g. arcsin matches before sin.
_OP_NAMES: tuple[str, ...] = (
    "arcsin", "arccos", "arctan", "limsup", "liminf",
    "sinh", "cosh", "tanh", "coth",
    "sin", "cos", "tan", "cot", "sec", "csc",
    "log", "exp", "lim", "sup", "inf", "min", "max",
    "arg", "det", "dim", "gcd", "hom", "ker", "deg",
    "mod", "sgn",
)

_LOOKALIKE_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"1", "l", "I", "|"}),
    frozenset({"0", "O", "o"}),
)

_SPACED_ENV_RE = re.compile(r"\\(?:begin|end)\s*\{\s*(?:[A-Za-z*]\s+)+[A-Za-z*]\s*\}")
_ENV_TAG_RE = re.compile(r"\\(begin|end)\s*\{([^}]+)\}")
_DOUBLE_SCRIPT_RE = re.compile(r"(\^\s*(?:\{[^{}]*\}|[^\s{}])\s*\^|_\s*(?:\{[^{}]*\}|[^\s{}])\s*_)")


def has_pdflatex(engine: str = "pdflatex") -> bool:
    """Return True if *engine* is available on PATH."""
    return bool(shutil.which(engine))


def has_gemini_api_key() -> bool:
    """Return True iff GEMINI_API_KEY is set and non-empty (never exposes value)."""
    return bool(os.environ.get("GEMINI_API_KEY", "").strip())


def check_brace_env_balance(latex: str) -> bool:
    """Fallback static syntax check when pdflatex is unavailable.

    Checks non-empty body, no spaced environment names, balanced unescaped
    braces, balanced ``\\begin{...}``/``\\end{...}`` pairs, and no bare double
    superscript/subscript.
    """
    body = strip_wrappers(latex or "")
    if not body.strip():
        return False
    if _SPACED_ENV_RE.search(body):
        return False
    if _DOUBLE_SCRIPT_RE.search(body):
        return False

    depth = 0
    i = 0
    while i < len(body):
        ch = body[i]
        if ch == "\\" and i + 1 < len(body):
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                return False
        i += 1
    if depth != 0:
        return False

    env_stack: list[str] = []
    for m in _ENV_TAG_RE.finditer(body):
        kind, name = m.group(1), m.group(2).strip()
        if not name or any(c.isspace() for c in name):
            return False
        if kind == "begin":
            env_stack.append(name)
        else:
            if not env_stack or env_stack[-1] != name:
                return False
            env_stack.pop()
    return not env_stack


def check_compiles(
    latex: str,
    *,
    use_pdflatex: bool | None = None,
    engine: str = "pdflatex",
    timeout: int = 20,
) -> tuple[bool, str]:
    """Check whether *latex* compiles, falling back to balance check if needed."""
    if use_pdflatex is None:
        use_pdflatex = has_pdflatex(engine)
    if use_pdflatex:
        return compiles(latex, engine=engine, timeout=timeout), "pdflatex"
    return check_brace_env_balance(latex), "balance_fallback"


def _matching_brace(toks: list[str], idx: int) -> int | None:
    depth = 0
    for j in range(idx, len(toks)):
        if toks[j] == "{":
            depth += 1
        elif toks[j] == "}":
            depth -= 1
            if depth == 0:
                return j
    return None


def loose_normalize(latex: str) -> list[str]:
    """Looser canonicalization for detecting normalization-only differences.

    Extends ``mathocr.normalize.normalize`` with:
    - ``postprocess.repair`` (re-gluing spaced environment names)
    - recursive bracing of unbraced single-token arguments inside nested groups
      (e.g. ``\\frac{\\sqrt 3}{2}`` -> ``\\frac{\\sqrt{3}}{2}``)
    - ``'`` -> ``\\prime``, ``\\cdot\\cdot\\cdot`` -> ``\\ldots``, ``| |`` -> ``\\|``
    - spelled-out operator names (``s i n`` -> ``\\sin``, ``m o d`` -> ``\\bmod``)
    - canonical sub/sup attachment order (``^{a}_{b}`` -> ``_{b}^{a}``)
    - dropping non-argument braces (including ``\\cos^{2}{t}`` -> ``\\cos^{2} t``)
    - stripping trailing sentence punctuation (``.``, ``,``, ``;``)
    """
    toks = normalize(repair(latex or ""))

    # 1. Brace unbraced arguments even inside nested groups (e.g. \frac{\sqrt 3}{2}).
    out: list[str] = []
    i = 0
    while i < len(toks):
        t = toks[i]
        out.append(t)
        i += 1
        if t in ARG_COMMANDS:
            if t == "\\sqrt" and i < len(toks) and toks[i] == "[":
                k = i
                while k < len(toks) and toks[k] != "]":
                    k += 1
                out.extend(toks[i : k + 1])
                i = k + 1
            for _ in range(ARG_COMMANDS[t]):
                if i >= len(toks):
                    break
                if toks[i] == "{":
                    break
                out.extend(["{", toks[i], "}"])
                i += 1
    toks = out

    # 2. Canonicalize primes, triple cdot, double bars, and spelled-out operators.
    out = []
    i = 0
    while i < len(toks):
        if toks[i : i + 3] == ["\\cdot", "\\cdot", "\\cdot"]:
            out.append("\\ldots")
            i += 3
            continue
        if toks[i : i + 2] == ["|", "|"]:
            out.append("\\|")
            i += 2
            continue
        if toks[i] == "'":
            if out and len(out) >= 2 and out[-2] == "^" and out[-1] == "{":
                out.append("\\prime")
            else:
                out.extend(["^", "{", "\\prime", "}"])
            i += 1
            continue
        matched = False
        for op in _OP_NAMES:
            length = len(op)
            if toks[i : i + length] == list(op):
                out.append("\\bmod" if op == "mod" else f"\\{op}")
                i += length
                matched = True
                break
        if matched:
            continue
        out.append(toks[i])
        i += 1
    toks = out

    # 3. Strip trailing sentence punctuation.
    while toks and toks[-1] in (".", ",", ";"):
        toks.pop()

    # 4. Canonicalize sub/sup order: ^ { A } _ { B } -> _ { B } ^ { A }.
    changed = True
    while changed:
        changed = False
        res: list[str] = []
        i = 0
        while i < len(toks):
            if toks[i] == "^" and i + 1 < len(toks) and toks[i + 1] == "{":
                k1 = _matching_brace(toks, i + 1)
                if (
                    k1 is not None
                    and k1 + 2 < len(toks)
                    and toks[k1 + 1] == "_"
                    and toks[k1 + 2] == "{"
                ):
                    k2 = _matching_brace(toks, k1 + 2)
                    if k2 is not None:
                        res.extend(toks[k1 + 1 : k2 + 1])
                        res.extend(toks[i : k1 + 1])
                        i = k2 + 1
                        changed = True
                        continue
            res.append(toks[i])
            i += 1
        toks = res

    # 5. Drop bare braces that are not required by ^, _, ARG_COMMANDS, or 2nd arg.
    prev: list[str] | None = None
    while prev != toks:
        prev = toks
        keep = [True] * len(toks)
        stack: list[tuple[int, bool, str | None]] = []
        first_arg_close: set[int] = set()
        for idx, tok in enumerate(toks):
            if tok == "{":
                before = toks[idx - 1] if idx else ""
                is_arg = (
                    before in ("^", "_", "]")
                    or before in ARG_COMMANDS
                    or (idx - 1) in first_arg_close
                )
                two_arg = before if before in ARG_COMMANDS and ARG_COMMANDS[before] == 2 else None
                stack.append((idx, is_arg, two_arg))
            elif tok == "}" and stack:
                open_idx, is_arg, two_arg = stack.pop()
                if not is_arg:
                    keep[idx] = keep[open_idx] = False
                elif two_arg is not None:
                    first_arg_close.add(idx)
        toks = [t for t, k in zip(toks, keep) if k]

    return toks


def is_case_or_script_pair(a: str, b: str) -> bool:
    """Return True when (a, b) is a pure case flip or 1/l/I/|, 0/O/o lookalike."""
    if a == b:
        return False
    if len(a) == 1 and len(b) == 1 and a.isalpha() and b.isalpha() and a.lower() == b.lower():
        return True
    for group in _LOOKALIKE_GROUPS:
        if a in group and b in group:
            return True
    return False


def has_ngram_loop(toks: list[str], *, max_n: int = 6, min_repeats: int = 3) -> bool:
    """Detect consecutive repeated n-grams typical of autoregressive loops."""
    n_toks = len(toks)
    for size in range(1, max_n + 1):
        needed = min_repeats if size >= 2 else max(5, min_repeats + 2)
        span = size * needed
        if n_toks < span:
            continue
        for i in range(n_toks - span + 1):
            gram = toks[i : i + size]
            if all(t in ("{", "}") for t in gram):
                continue
            if all(toks[i + k * size : i + (k + 1) * size] == gram for k in range(1, needed)):
                return True
    return False


def _brace_depths(toks: list[str]) -> list[int]:
    depths: list[int] = []
    d = 0
    for t in toks:
        if t == "{":
            depths.append(d)
            d += 1
        elif t == "}":
            d = max(0, d - 1)
            depths.append(d)
        else:
            depths.append(d)
    return depths


def _has_scope_shift(rt: list[str], ht: list[str], ops: Any) -> bool:
    """Detect tokens moved across brace-group depth (e.g. outside -> inside \\frac or \\sqrt)."""
    r_depths = _brace_depths(rt)
    h_depths = _brace_depths(ht)
    del_by_tok: dict[str, set[int]] = {}
    ins_by_tok: dict[str, set[int]] = {}
    for op in ops:
        if op.tag == "delete":
            del_by_tok.setdefault(rt[op.src_pos], set()).add(r_depths[op.src_pos])
        elif op.tag == "insert":
            ins_by_tok.setdefault(ht[op.dest_pos], set()).add(h_depths[op.dest_pos])
    for tok, rd_set in del_by_tok.items():
        id_set = ins_by_tok.get(tok)
        if id_set and any(rd != hd for rd in rd_set for hd in id_set):
            return True
    return False


def classify_failure(
    ref: str,
    hyp: str,
    *,
    hyp_compiles: bool | None = None,
    repaired_compiles: bool | None = None,
    compile_method: str | None = None,
    use_pdflatex: bool | None = None,
) -> dict[str, Any]:
    """Classify a single failed (ref, hyp) pair with primary cluster and secondary tags."""
    rt = normalize(ref or "")
    ht = normalize(hyp or "")

    if hyp_compiles is None:
        hyp_compiles, compile_method = check_compiles(hyp or "", use_pdflatex=use_pdflatex)
    if compile_method is None:
        compile_method = "pdflatex" if (use_pdflatex or has_pdflatex()) else "balance_fallback"
    if not hyp_compiles and repaired_compiles is None:
        repaired_compiles, _ = check_compiles(repair(hyp or ""), use_pdflatex=(compile_method == "pdflatex"))

    loose_r = loose_normalize(ref or "")
    loose_h = loose_normalize(hyp or "")
    is_norm_only = (loose_r == loose_h) or (normalize(repair(ref or "")) == normalize(repair(hyp or "")))

    is_empty = len(ht) == 0
    is_prefix_trunc = len(ht) >= 2 and len(ht) <= len(rt) - 3 and rt[: len(ht)] == ht
    is_short_trunc = len(rt) >= 6 and len(ht) <= len(rt) * 0.4
    is_trunc = is_empty or is_prefix_trunc or is_short_trunc
    is_long_runaway = len(ht) >= max(2 * len(rt) + 6, 20) or len(ht) >= 256
    is_loop = has_ngram_loop(ht) and not has_ngram_loop(rt)
    is_trunc_or_runaway = is_trunc or is_long_runaway or is_loop

    ops = Levenshtein.editops(rt, ht)
    dist = len(ops)
    subs = [(rt[op.src_pos], ht[op.dest_pos]) for op in ops if op.tag == "replace"]
    dels = [rt[op.src_pos] for op in ops if op.tag == "delete"]
    inss = [ht[op.dest_pos] for op in ops if op.tag == "insert"]

    all_changed = [a for a, _ in subs] + [b for _, b in subs] + dels + inss
    no_struct_changed = not any(t in STRUCTURAL_TOKENS for t in all_changed)

    is_case_script = (
        dist > 0
        and not dels
        and not inss
        and no_struct_changed
        and all(is_case_or_script_pair(a, b) for a, b in subs)
    )
    is_symbol_conf = (
        dist > 0
        and no_struct_changed
        and (dist <= 2 or (not dels and not inss and len(set(subs)) <= 2))
    )

    r_struct = [t for t in rt if t in STRUCTURAL_TOKENS]
    h_struct = [t for t in ht if t in STRUCTURAL_TOKENS]
    has_struct_tokens = (r_struct != h_struct) or (not no_struct_changed)
    has_scope_shift = _has_scope_shift(rt, ht, ops)
    is_structure = has_struct_tokens or has_scope_shift

    # Collect all applicable secondary tags.
    tags: list[str] = []
    if not hyp_compiles:
        tags.append("non_compiling")
        if repaired_compiles:
            tags.append("repair_fixes_compile")
        if compile_method != "pdflatex":
            tags.append("compile_fallback")
    if is_norm_only:
        tags.append("normalization_only")
    if is_trunc:
        tags.append("truncation")
    if is_long_runaway:
        tags.append("runaway")
    if is_loop:
        tags.append("ngram_loop")
    if is_case_script:
        tags.append("case_or_script")
    if is_symbol_conf and not is_case_script:
        tags.append("symbol_confusion")
    if has_struct_tokens:
        tags.append("structure_tokens")
    if has_scope_shift:
        tags.append("structure_scope")

    # Assign ONE primary cluster by the ordered rule list.
    if not hyp_compiles:
        cluster = "non_compiling"
    elif is_norm_only:
        cluster = "normalization_only"
    elif is_trunc_or_runaway:
        cluster = "truncation_or_runaway"
    elif is_case_script:
        cluster = "case_or_script"
    elif is_symbol_conf:
        cluster = "symbol_confusion"
    elif is_structure:
        cluster = "structure"
    else:
        cluster = "other_unlabelled"
        tags.append("multi_error")

    confusion_pairs: list[list[str]] = []
    if cluster in ("case_or_script", "symbol_confusion"):
        confusion_pairs = [[a, b] for a, b in subs]

    return {
        "cluster": cluster,
        "secondary_tags": tags,
        "token_edit_distance": dist,
        "ref_len": len(rt),
        "hyp_len": len(ht),
        "hyp_compiles": bool(hyp_compiles),
        "repaired_compiles": bool(repaired_compiles) if not hyp_compiles else True,
        "compile_method": compile_method,
        "confusion_pairs": confusion_pairs,
    }


def load_failures(
    pred_dir: str | os.PathLike[str],
    sources: tuple[str, ...] = DEFAULT_SOURCES,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Load prediction JSONLs, compute per-source metrics, and return failed rows."""
    pred_path = Path(pred_dir)
    failures: list[dict[str, Any]] = []
    source_stats: dict[str, dict[str, Any]] = {}

    for src in sources:
        path = pred_path / f"{src}.jsonl"
        if not path.exists():
            continue
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        refs = [r["ref"] for r in rows]
        hyps = [r["hyp"] for r in rows]
        metrics = score_pairs(refs, hyps)
        src_fails = 0
        for r in rows:
            if normalize(r["ref"]) != normalize(r["hyp"]):
                src_fails += 1
                failures.append({
                    "id": r["id"],
                    "source": r.get("source", src),
                    "ref": r["ref"],
                    "hyp": r["hyp"],
                    "seconds": r.get("seconds"),
                })
        source_stats[src] = {
            "n": len(rows),
            "failures": src_fails,
            "exact_match": metrics["exact_match"],
        }
    return failures, source_stats


def cluster_failures(
    failures: list[dict[str, Any]],
    *,
    use_pdflatex: bool | None = None,
    workers: int = 8,
) -> tuple[list[dict[str, Any]], str]:
    """Run deterministic clustering over all failure records."""
    if use_pdflatex is None:
        use_pdflatex = has_pdflatex()
    compile_method = "pdflatex" if use_pdflatex else "balance_fallback"

    def _compile_one(item: dict[str, Any]) -> tuple[bool, bool]:
        ok, _ = check_compiles(item["hyp"], use_pdflatex=use_pdflatex)
        if ok:
            return True, True
        rep_ok, _ = check_compiles(repair(item["hyp"]), use_pdflatex=use_pdflatex)
        return False, rep_ok

    if failures and use_pdflatex and workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            compile_results = list(ex.map(_compile_one, failures))
    else:
        compile_results = [_compile_one(item) for item in failures]

    clustered: list[dict[str, Any]] = []
    for item, (ok, rep_ok) in zip(failures, compile_results):
        info = classify_failure(
            item["ref"],
            item["hyp"],
            hyp_compiles=ok,
            repaired_compiles=rep_ok,
            compile_method=compile_method,
            use_pdflatex=use_pdflatex,
        )
        rec = {
            "id": item["id"],
            "source": item["source"],
            "ref": item["ref"],
            "hyp": item["hyp"],
            "seconds": item.get("seconds"),
            "deterministic_cluster": info["cluster"],
            "cluster": info["cluster"],
            "secondary_tags": info["secondary_tags"],
            "token_edit_distance": info["token_edit_distance"],
            "ref_len": info["ref_len"],
            "hyp_len": info["hyp_len"],
            "hyp_compiles": info["hyp_compiles"],
            "repaired_compiles": info["repaired_compiles"],
            "confusion_pairs": info["confusion_pairs"],
            "gemini_label": None,
            "gemini_reason": None,
        }
        clustered.append(rec)
    return clustered, compile_method


# ---------------------------------------------------------------------------
# Step 2: Gemini 4 labelling for the `other_unlabelled` residual only
# ---------------------------------------------------------------------------

def build_residual_prompt(ref: str, hyp: str) -> str:
    """Build a text-only prompt asking Gemini 4 to label one residual failure."""
    choices = ", ".join(CLUSTERS)
    return (
        "You are classifying a Math-OCR LaTeX prediction failure.\n"
        f"Choose exactly ONE primary cluster from: [{choices}].\n"
        "Respond with valid JSON only: {\"cluster\": \"<name>\", \"reason\": \"<one-line reason>\"}.\n"
        f"Reference LaTeX: {ref}\n"
        f"Hypothesis LaTeX: {hyp}\n"
    )


def estimate_residual_cost(
    items: list[dict[str, Any]],
    *,
    model: str = DEFAULT_GEMINI_MODEL,
    est_visible_output_tokens: int = DEFAULT_EST_VISIBLE_OUTPUT_TOKENS,
    est_thinking_tokens: int = DEFAULT_EST_THINKING_TOKENS,
) -> dict[str, Any]:
    """Estimate total input tokens, billed output tokens, and USD for residual items."""
    validate_model(model)
    total_inp = 0
    total_out = 0
    for item in items:
        prompt = build_residual_prompt(item["ref"], item["hyp"])
        inp, out = estimate_call_tokens(
            prompt,
            has_image=False,
            est_visible_output_tokens=est_visible_output_tokens,
            est_thinking_tokens=est_thinking_tokens,
        )
        total_inp += inp
        total_out += out
    est_usd = calculate_cost_usd(model, total_inp, total_out)
    return {
        "model": model,
        "item_count": len(items),
        "est_input_tokens": total_inp,
        "est_billed_output_tokens": total_out,
        "est_usd": round(est_usd, 6),
    }


def parse_gemini_label(text: str) -> tuple[str | None, str]:
    """Parse JSON response from Gemini 4 and validate cluster name."""
    raw = (text or "").strip()
    if raw.startswith("```"):
        lines = [ln for ln in raw.splitlines() if not ln.strip().startswith("```")]
        raw = "\n".join(lines).strip()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, re.S)
        if not m:
            return None, "unparseable response"
        try:
            data = json.loads(m.group(0))
        except json.JSONDecodeError:
            return None, "unparseable response"
    if not isinstance(data, dict):
        return None, "non-object response"
    cluster = data.get("cluster")
    reason = str(data.get("reason", "")).strip()
    if cluster not in CLUSTERS:
        return None, reason or f"invalid cluster {cluster!r}"
    return cluster, reason


def label_residual_with_gemini(
    records: list[dict[str, Any]],
    *,
    model: str = DEFAULT_GEMINI_MODEL,
    max_usd: float = DEFAULT_MAX_USD,
    dry_run: bool = False,
    ledger_path: str | os.PathLike[str] | None = None,
    est_visible_output_tokens: int = DEFAULT_EST_VISIBLE_OUTPUT_TOKENS,
    est_thinking_tokens: int = DEFAULT_EST_THINKING_TOKENS,
    sdk_client: Any | None = None,
    on_update: Callable[[list[dict[str, Any]], dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Label only ``other_unlabelled`` records using Gemini 4 under a hard USD cap.

    Updates *records* in place and returns a ``gemini_usage`` summary dict.
    """
    validate_model(model)
    if max_usd <= 0:
        raise ValueError("max_usd must be positive.")

    residual = [r for r in records if r["cluster"] == "other_unlabelled"]
    estimate = estimate_residual_cost(
        residual,
        model=model,
        est_visible_output_tokens=est_visible_output_tokens,
        est_thinking_tokens=est_thinking_tokens,
    )

    usage: dict[str, Any] = {
        "model": model,
        "max_usd": float(max_usd),
        "input_tokens": 0,
        "output_tokens": 0,
        "thinking_tokens": 0,
        "billed_output_tokens": 0,
        "usd": 0.0,
        "items_total_residual": len(residual),
        "items_labelled": 0,
        "dry_run": bool(dry_run),
        "budget_stopped": False,
        "skipped_reason": None,
        "estimate": estimate,
    }

    if not residual:
        usage["skipped_reason"] = "no residual other_unlabelled items"
        return usage

    if dry_run:
        usage["skipped_reason"] = "dry_run"
        return usage

    if sdk_client is None and not has_gemini_api_key():
        usage["skipped_reason"] = "GEMINI_API_KEY not set"
        return usage

    meter = CostMeter(max_usd=max_usd, ledger_path=ledger_path)
    client = GeminiClient(
        model=model,
        cost_meter=meter,
        est_thinking_tokens=est_thinking_tokens,
        sdk_client=sdk_client,
    )

    for rec in residual:
        prompt = build_residual_prompt(rec["ref"], rec["hyp"])
        try:
            res = client.generate(
                prompt,
                call_id=rec["id"],
                mode="error_cluster",
                est_visible_output_tokens=est_visible_output_tokens,
                temperature=0.0,
            )
        except BudgetExceededError:
            usage["budget_stopped"] = True
            break

        label, reason = parse_gemini_label(res.text)
        rec["gemini_label"] = label
        rec["gemini_reason"] = reason
        if label is not None:
            rec["cluster"] = label
            if "gemini_labelled" not in rec["secondary_tags"]:
                rec["secondary_tags"].append("gemini_labelled")
            usage["items_labelled"] += 1

        summary = meter.summary()
        usage["input_tokens"] = summary["input_tokens"]
        usage["output_tokens"] = summary["output_tokens"]
        usage["thinking_tokens"] = summary["thinking_tokens"]
        usage["billed_output_tokens"] = summary["billed_output_tokens"]
        usage["usd"] = summary["spent_usd"]

        if on_update is not None:
            on_update(records, usage)

    summary = meter.summary()
    usage["input_tokens"] = summary["input_tokens"]
    usage["output_tokens"] = summary["output_tokens"]
    usage["thinking_tokens"] = summary["thinking_tokens"]
    usage["billed_output_tokens"] = summary["billed_output_tokens"]
    usage["usd"] = summary["spent_usd"]
    return usage


# ---------------------------------------------------------------------------
# Aggregation and report rendering
# ---------------------------------------------------------------------------

def summarize_clusters(
    records: list[dict[str, Any]],
    source_stats: dict[str, dict[str, Any]],
    *,
    compile_method: str,
    gemini_usage: dict[str, Any],
    sources: tuple[str, ...] = DEFAULT_SOURCES,
    examples_per_cluster: int = 3,
    top_k_confusions: int = 20,
) -> dict[str, Any]:
    """Build the machine-readable report dictionary for ``v1_error_clusters.json``."""
    active_sources = [s for s in sources if s in source_stats] or sorted({r["source"] for r in records})

    counts_by_source: dict[str, dict[str, int]] = {
        src: {c: 0 for c in CLUSTERS} for src in active_sources
    }
    overall_counts: dict[str, int] = {c: 0 for c in CLUSTERS}
    secondary_tag_counts: Counter[str] = Counter()
    confusion_counter: Counter[tuple[str, str]] = Counter()
    examples: dict[str, list[dict[str, Any]]] = {c: [] for c in CLUSTERS}

    for rec in records:
        c = rec["cluster"]
        src = rec["source"]
        if src not in counts_by_source:
            counts_by_source[src] = {cl: 0 for cl in CLUSTERS}
        counts_by_source[src][c] = counts_by_source[src].get(c, 0) + 1
        overall_counts[c] = overall_counts.get(c, 0) + 1
        for tag in rec.get("secondary_tags", []):
            secondary_tag_counts[tag] += 1
        for pair in rec.get("confusion_pairs", []):
            if len(pair) == 2:
                confusion_counter[(pair[0], pair[1])] += 1
        if len(examples[c]) < examples_per_cluster:
            examples[c].append({
                "id": rec["id"],
                "source": rec["source"],
                "ref": rec["ref"],
                "hyp": rec["hyp"],
                "secondary_tags": rec["secondary_tags"],
            })

    top_confusions = [
        {"ref": a, "hyp": b, "count": cnt}
        for (a, b), cnt in confusion_counter.most_common(top_k_confusions)
    ]

    return {
        "rule_order": [{"cluster": c, "rule": desc} for c, desc in RULE_ORDER],
        "compile_method": compile_method,
        "total_samples": sum(s["n"] for s in source_stats.values()),
        "total_failures": len(records),
        "sources": source_stats,
        "counts": {
            "overall": overall_counts,
            "by_source": counts_by_source,
        },
        "secondary_tag_counts": dict(secondary_tag_counts.most_common()),
        "top_confusion_pairs": top_confusions,
        "examples": examples,
        "gemini_usage": gemini_usage,
        "samples": records,
    }


def _md_code(s: str) -> str:
    clean = (s or "").replace("\n", " ").replace("|", "\\|")
    if "`" in clean:
        return f"`` {clean} ``"
    return f"`{clean}`"


def render_markdown_report(report: dict[str, Any]) -> str:
    """Render ``results/v1_error_clusters.md`` from the summary report dict."""
    sources = list(report["counts"]["by_source"].keys())
    total_fail = max(1, report["total_failures"])
    overall = report["counts"]["overall"]
    by_src = report["counts"]["by_source"]
    src_totals = {s: max(1, sum(by_src[s].values())) for s in sources}
    g = report["gemini_usage"]

    lines: list[str] = [
        "# v1 Math-OCR Evaluation Error Clusters",
        "",
        f"- **Total evaluated samples**: {report['total_samples']}",
        f"- **Total failures** (`normalize(ref) != normalize(hyp)`): {report['total_failures']}",
        f"- **Compile check method**: `{report['compile_method']}`",
        (
            f"- **Step 2 Gemini labelling**: model=`{g['model']}`, "
            f"residual={g['items_total_residual']}, labelled={g['items_labelled']}, "
            f"actual spend=`${g['usd']:.6f}` (cap `${g['max_usd']:.2f}`)"
            + (f" — skipped ({g['skipped_reason']})" if g.get("skipped_reason") else "")
            + (" — stopped at budget cap" if g.get("budget_stopped") else "")
        ),
        "",
        "## Ordered Deterministic Rule Precedence",
        "",
        "Each failure is assigned **one primary cluster** by the first matching rule below (all matching conditions are also recorded in `secondary_tags`):",
        "",
    ]
    for idx, entry in enumerate(report["rule_order"], start=1):
        lines.append(f"{idx}. **`{entry['cluster']}`** — {entry['rule']}")

    lines.extend([
        "",
        "## Cluster Counts by Test Set",
        "",
        "| Cluster | " + " | ".join(sources) + " | Overall | % of Failures |",
        "|---|" + "|".join(["---:" for _ in sources]) + "|---:|---:|",
    ])
    for c in CLUSTERS:
        row_cells = []
        for s in sources:
            cnt = by_src[s].get(c, 0)
            pct = 100.0 * cnt / src_totals[s]
            row_cells.append(f"{cnt} ({pct:.1f}%)")
        oc = overall.get(c, 0)
        opct = 100.0 * oc / total_fail
        lines.append(f"| `{c}` | " + " | ".join(row_cells) + f" | **{oc}** | {opct:.1f}% |")

    total_row = [str(sum(by_src[s].values())) for s in sources]
    lines.append(f"| **Total** | " + " | ".join(total_row) + f" | **{report['total_failures']}** | 100.0% |")

    lines.extend([
        "",
        "## Top Symbol & Case Confusion Pairs",
        "",
        "| Rank | Reference token | Predicted token | Count |",
        "|---:|---|---|---:|",
    ])
    for idx, item in enumerate(report["top_confusion_pairs"][:15], start=1):
        lines.append(f"| {idx} | {_md_code(item['ref'])} | {_md_code(item['hyp'])} | {item['count']} |")

    lines.extend([
        "",
        "## Examples per Cluster (up to 3)",
        "",
    ])
    for c in CLUSTERS:
        exs = report["examples"].get(c, [])
        lines.append(f"### `{c}` ({overall.get(c, 0)})")
        if not exs:
            lines.append("_No examples in this cluster._")
            lines.append("")
            continue
        for ex in exs:
            lines.append(f"- **`{ex['id']}`** ({ex['source']})")
            lines.append(f"  - ref: {_md_code(ex['ref'])}")
            lines.append(f"  - hyp: {_md_code(ex['hyp'])}")
        lines.append("")

    # Implied data and training fixes section
    repair_fixes = report["secondary_tag_counts"].get("repair_fixes_compile", 0)
    lines.extend([
        "## Implied Data and Training Fixes",
        "",
        f"- **`symbol_confusion` ({overall.get('symbol_confusion', 0)}) & `case_or_script` ({overall.get('case_or_script', 0)})** — Largest error share. Visually similar glyphs (`\\vartheta`/`v`, `r`/`n`, `w`/`\\omega`, `b`/`6`, `\\rho`/`p`, `C`/`c`, `s`/`S`) indicate the frozen vision encoder lacks fine-grained stroke discrimination. **Fix**: unfreeze the vision tower (or top blocks / higher-rank LoRA on vision + projector), render/upscale crops at higher resolution, and oversample training examples containing top confusion pairs.",
        f"- **`structure` ({overall.get('structure', 0)})** — Subscript/superscript placement, fraction/sqrt scope, and bracket mismatches dominate multi-token errors. **Fix**: add synthetic structural compositions (nested fractions, scripts on sums/integrals, matrices) and keep a balanced mix of MathWriting + CROHME + im2latex with consistent target normalization.",
        f"- **`normalization_only` ({overall.get('normalization_only', 0)})** — Pure convention mismatches (spelled-out operators `s i n`/`c o s`/`l o g` from MathWriting leaking into CROHME, unbraced `\\sqrt 3` inside `\\frac`, `'` vs `\\prime`, `\\cdot\\cdot\\cdot` vs `\\ldots`, extra braces after `^{{...}}`, sub/sup ordering). **Fix**: update `mathocr/normalize.py` and re-normalize training targets so all datasets share one canonical operator/brace/prime representation before v2 fine-tuning.",
        f"- **`non_compiling` ({overall.get('non_compiling', 0)}; {repair_fixes} fixed by `postprocess.repair`)** — Most compile failures are spaced environment names (`\\begin {{ m a t r i x }}`) caused by token-spaced training targets; the rest are double scripts (`^ {{ 7 }} ^ {{ 5 }}`). **Fix**: keep environment names glued in training targets (or always apply `postprocess.repair` at inference) and consider lightweight grammar/brace-constrained decoding to block double scripts.",
        f"- **`truncation_or_runaway` ({overall.get('truncation_or_runaway', 0)})** — Nearly eliminated in v1 finetuned_final (only rare blank/dot collapses). Keep EOS/length monitoring in v2 eval.",
        "- **Regression & property tests to add**:",
        "  - `normalization_only` -> unit/property tests in `tests/test_normalize.py` for idempotence and canonicalization of nested `\\sqrt`, operator names, primes, and sub/sup order.",
        "  - `non_compiling` -> regression tests for `postprocess.repair` on spaced environments and brace/double-script checks in `tests/test_error_clusters.py`.",
        "  - `truncation_or_runaway`, `case_or_script`, `symbol_confusion`, `structure` -> deterministic rule tests + budget cap / dry-run / key non-leakage tests in `tests/test_error_clusters.py`.",
        "",
    ])
    return "\n".join(lines)
