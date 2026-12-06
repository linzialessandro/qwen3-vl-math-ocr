"""Unit tests for deterministic error clustering, Gemini Step 2 budget guard, and key non-leakage."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from mathocr.error_clusters import (
    CLUSTERS,
    check_brace_env_balance,
    classify_failure,
    label_residual_with_gemini,
    loose_normalize,
    parse_gemini_label,
    render_markdown_report,
    summarize_clusters,
)
from scripts import cluster_errors as cli


class _FakeModels:
    def __init__(self, replies: list[dict[str, object]], input_tokens: int = 120, output_tokens: int = 25, thinking_tokens: int = 80):
        self.replies = list(replies)
        self.calls: list[dict[str, object]] = []
        self._inp = input_tokens
        self._out = output_tokens
        self._think = thinking_tokens

    def generate_content(self, *, model, contents, config):
        idx = len(self.calls)
        self.calls.append({"model": model, "contents": contents, "config": config})
        payload = self.replies[idx] if idx < len(self.replies) else {"cluster": "structure", "reason": "default"}
        return SimpleNamespace(
            text=json.dumps(payload),
            usage_metadata={
                "prompt_token_count": self._inp,
                "candidates_token_count": self._out,
                "thoughts_token_count": self._think,
            },
        )


class _FakeSDKClient:
    def __init__(self, replies: list[dict[str, object]], **usage_kwargs):
        self.models = _FakeModels(replies, **usage_kwargs)


# ---------------------------------------------------------------------------
# Step 1: Deterministic rule tests (fast, no pdflatex required)
# ---------------------------------------------------------------------------

def test_non_compiling_rules_and_balance_fallback():
    assert check_brace_env_balance(r"\frac{a}{b}") is True
    assert check_brace_env_balance(r"\begin { m a t r i x } a & b \end { m a t r i x }") is False
    assert check_brace_env_balance(r"\frac{a}{b") is False
    assert check_brace_env_balance(r"x^{2}^{3}") is False

    res_env = classify_failure(
        r"\begin{matrix} a & b \\ c & d \end{matrix}",
        r"\begin { m a t r i x } a & b \\ c & e \end { m a t r i x }",
        use_pdflatex=False,
    )
    assert res_env["cluster"] == "non_compiling"
    assert "repair_fixes_compile" in res_env["secondary_tags"]
    assert "compile_fallback" in res_env["secondary_tags"]

    res_double_sup = classify_failure(r"3^7 c^5", r"3 ^ { 7 } ^ { 5 }", use_pdflatex=False)
    assert res_double_sup["cluster"] == "non_compiling"
    assert "repair_fixes_compile" not in res_double_sup["secondary_tags"]


@pytest.mark.parametrize(
    "ref,hyp",
    [
        (r"\frac{\sqrt 3}{2}", r"\frac{\sqrt{3}}{2}"),
        (r"\cos^2{t} - \cos^2{\theta}", r"\cos^2 t - \cos^2 \theta"),
        (r"C = - m \cos a", r"C = - m c o s a"),
        (r"L_g'(v)", r"L_g^{\prime}(v)"),
        (r"x_1^2 + y", r"x^2_1 + y"),
        (r"a \ldots b", r"a \cdot \cdot \cdot b"),
        (r"a = b.", r"a = b"),
        (r"\| x \|", r"| | x | |"),
    ],
)
def test_normalization_only_rule(ref, hyp):
    assert loose_normalize(ref) == loose_normalize(hyp)
    res = classify_failure(ref, hyp, use_pdflatex=False)
    assert res["cluster"] == "normalization_only"


def test_truncation_or_runaway_rule():
    res_empty = classify_failure(r"a + b = c", "", use_pdflatex=False)
    assert res_empty["cluster"] == "non_compiling"  # empty fails compile first
    assert "truncation" in res_empty["secondary_tags"]

    res_short = classify_failure(r"\frac{1}{x^2} + y^2 = 1", ".", use_pdflatex=False)
    assert res_short["cluster"] == "truncation_or_runaway"
    assert "truncation" in res_short["secondary_tags"]

    res_prefix = classify_failure(r"a + b + c + d + e", r"a + b", use_pdflatex=False)
    assert res_prefix["cluster"] == "truncation_or_runaway"

    res_loop = classify_failure(r"x + y = 1", r"x + y + y + y + y = 1", use_pdflatex=False)
    assert res_loop["cluster"] == "truncation_or_runaway"
    assert "ngram_loop" in res_loop["secondary_tags"]

    # Nested closing braces are valid LaTeX, not an autoregressive loop.
    res_nested = classify_failure(
        r"I = \frac{P_0}{\Omega r^2}",
        r"I = \frac{p_0}{\sqrt{1 - \frac{2}{r^2}}}",
        use_pdflatex=False,
    )
    assert res_nested["cluster"] == "structure"
    assert "ngram_loop" not in res_nested["secondary_tags"]


@pytest.mark.parametrize(
    "ref,hyp,pair",
    [
        (r"C \leq 7", r"c \leq 7", ["C", "c"]),
        (r"x + 0 = K", r"x + O = k", ["0", "O"]),
        (r"1 + x", r"l + x", ["1", "l"]),
    ],
)
def test_case_or_script_rule(ref, hyp, pair):
    res = classify_failure(ref, hyp, use_pdflatex=False)
    assert res["cluster"] == "case_or_script"
    assert pair in res["confusion_pairs"]


def test_symbol_confusion_rule():
    res1 = classify_failure(r"x + \xi = 6", r"x + \epsilon = G", use_pdflatex=False)
    assert res1["cluster"] == "symbol_confusion"
    assert ["\\xi", "\\epsilon"] in res1["confusion_pairs"]
    assert ["6", "G"] in res1["confusion_pairs"]

    # Repeated same confusion pair across formula
    res_rep = classify_failure(
        r"2\pi - \frac{2\pi}{3} = \frac{4\pi}{3}",
        r"2 x - \frac{2 x}{3} = \frac{4 x}{3}",
        use_pdflatex=False,
    )
    assert res_rep["cluster"] == "symbol_confusion"
    assert ["\\pi", "x"] in res_rep["confusion_pairs"]


def test_structure_rule_tokens_and_scope_shift():
    res_sub = classify_failure(r"\sin k_n x^5", r"\sin k n x^5", use_pdflatex=False)
    assert res_sub["cluster"] == "structure"
    assert "structure_tokens" in res_sub["secondary_tags"]

    res_scope = classify_failure(r"\frac{2}{3} k + 2", r"\frac{2 k + 2}{3}", use_pdflatex=False)
    assert res_scope["cluster"] == "structure"
    assert "structure_scope" in res_scope["secondary_tags"]


def test_other_unlabelled_residual():
    res = classify_failure(r"x + y + z = a", r"\alpha + \beta + \gamma = \delta", use_pdflatex=False)
    assert res["cluster"] == "other_unlabelled"
    assert "multi_error" in res["secondary_tags"]


# ---------------------------------------------------------------------------
# Step 2: Gemini budget cap, dry-run, model allow-list, and key non-leakage
# ---------------------------------------------------------------------------

def _make_records():
    return [
        {
            "id": "s1",
            "source": "crohme2019",
            "ref": r"C \leq 7",
            "hyp": r"c \leq 7",
            "deterministic_cluster": "case_or_script",
            "cluster": "case_or_script",
            "secondary_tags": ["case_or_script"],
            "confusion_pairs": [["C", "c"]],
            "gemini_label": None,
            "gemini_reason": None,
        },
        {
            "id": "r1",
            "source": "mathwriting",
            "ref": r"x + y + z = a",
            "hyp": r"\alpha + \beta + \gamma = \delta",
            "deterministic_cluster": "other_unlabelled",
            "cluster": "other_unlabelled",
            "secondary_tags": ["multi_error"],
            "confusion_pairs": [],
            "gemini_label": None,
            "gemini_reason": None,
        },
        {
            "id": "r2",
            "source": "im2latex",
            "ref": r"a + b + c = 0",
            "hyp": r"p + q + r = 1",
            "deterministic_cluster": "other_unlabelled",
            "cluster": "other_unlabelled",
            "secondary_tags": ["multi_error"],
            "confusion_pairs": [],
            "gemini_label": None,
            "gemini_reason": None,
        },
    ]


def test_parse_gemini_label():
    c, reason = parse_gemini_label('```json\n{"cluster": "symbol_confusion", "reason": "multiple glyphs"}\n```')
    assert c == "symbol_confusion"
    assert reason == "multiple glyphs"

    c_bad, _ = parse_gemini_label('{"cluster": "invented_cluster", "reason": "nope"}')
    assert c_bad is None


def test_step2_dry_run_and_model_guard(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    records = _make_records()
    fake = _FakeSDKClient([])

    usage = label_residual_with_gemini(records, model="gemini-4-hydrogen", max_usd=1.00, dry_run=True, sdk_client=fake)
    assert usage["dry_run"] is True
    assert usage["items_total_residual"] == 2
    assert usage["items_labelled"] == 0
    assert usage["usd"] == 0.0
    assert len(fake.models.calls) == 0

    with pytest.raises(ValueError, match="Unsupported Gemini model"):
        label_residual_with_gemini(records, model="gemini-2.5-flash", max_usd=1.00, dry_run=True)


def test_step2_skips_gracefully_without_api_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    records = _make_records()
    usage = label_residual_with_gemini(records, model="gemini-4-hydrogen", max_usd=1.00, dry_run=False)
    assert usage["skipped_reason"] == "GEMINI_API_KEY not set"
    assert usage["items_labelled"] == 0
    assert usage["usd"] == 0.0
    assert records[1]["cluster"] == "other_unlabelled"


def test_step2_budget_cap_hard_stops_and_saves_partial():
    records = _make_records()
    # Set est_thinking_tokens=1000 so estimated call cost on hydrogen is ~$0.0082.
    # Give max_usd=0.012: first call succeeds (actual cost ~$0.004 via high output tokens),
    # second call's pre-call estimate pushes projected spend > 0.012 and hard-stops.
    fake = _FakeSDKClient(
        [
            {"cluster": "symbol_confusion", "reason": "all variables misread"},
            {"cluster": "structure", "reason": "should not be reached"},
        ],
        input_tokens=500,
        output_tokens=100,
        thinking_tokens=500,
    )
    saved_snapshots: list[int] = []

    def _on_update(cur_records, cur_usage):
        saved_snapshots.append(cur_usage["items_labelled"])

    usage = label_residual_with_gemini(
        records,
        model="gemini-4-hydrogen",
        max_usd=0.012,
        est_thinking_tokens=1000,
        sdk_client=fake,
        on_update=_on_update,
    )
    assert len(fake.models.calls) == 1
    assert usage["budget_stopped"] is True
    assert usage["items_labelled"] == 1
    assert saved_snapshots == [1]
    assert records[0]["cluster"] == "case_or_script"  # untouched
    assert records[1]["cluster"] == "symbol_confusion"  # labelled
    assert records[2]["cluster"] == "other_unlabelled"  # left unlabelled after cap


def test_key_non_leakage_across_outputs_and_logs(tmp_path: Path, monkeypatch, capsys):
    sentinel_key = "FAKE_TEST_SENTINEL_KEY_DO_NOT_LEAK_9876"
    monkeypatch.setenv("GEMINI_API_KEY", sentinel_key)

    pred_dir = tmp_path / "preds"
    pred_dir.mkdir()
    sample = {"id": "mw-1", "source": "mathwriting", "ref": r"x + y + z = a", "hyp": r"\alpha + \beta + \gamma = \delta", "seconds": 0.1}
    (pred_dir / "mathwriting.jsonl").write_text(json.dumps(sample) + "\n", encoding="utf-8")

    json_out = tmp_path / "out.json"
    md_out = tmp_path / "out.md"
    ledger = tmp_path / "ledger.jsonl"

    # Dry-run via CLI
    rc = cli.main([
        "--pred-dir", str(pred_dir),
        "--json-out", str(json_out),
        "--md-out", str(md_out),
        "--no-pdflatex",
        "--gemini",
        "--dry-run",
    ])
    assert rc == 0
    captured = capsys.readouterr()
    assert sentinel_key not in captured.out
    assert sentinel_key not in captured.err

    # Also run Step 2 with a fake client and write ledger + JSON + MD
    records = _make_records()
    fake = _FakeSDKClient([{"cluster": "symbol_confusion", "reason": "vars"}, {"cluster": "structure", "reason": "ops"}])
    usage = label_residual_with_gemini(records, model="gemini-4-hydrogen", max_usd=1.00, ledger_path=ledger, sdk_client=fake)
    report = summarize_clusters(
        records,
        {"crohme2019": {"n": 1, "failures": 1, "exact_match": 0.0},
         "mathwriting": {"n": 1, "failures": 1, "exact_match": 0.0},
         "im2latex": {"n": 1, "failures": 1, "exact_match": 0.0}},
        compile_method="balance_fallback",
        gemini_usage=usage,
    )
    json_text = json.dumps(report, indent=2)
    md_text = render_markdown_report(report)
    ledger_text = ledger.read_text(encoding="utf-8")

    for blob in (json_text, md_text, ledger_text):
        assert sentinel_key not in blob
    for c in CLUSTERS:
        assert c in report["counts"]["overall"]
