"""CPU-only, no-network tests for mathocr/gemini.py and scripts/gemini_eval.py."""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from mathocr.gemini import (
    ALLOWED_MODELS,
    MODEL_PRICES_PER_M,
    REPO_ROOT,
    BudgetExceededError,
    CostMeter,
    GeminiClient,
    assert_not_under_data,
    calculate_cost_usd,
    estimate_call_cost_usd,
    estimate_input_tokens,
    extract_usage,
    validate_model,
)
import scripts.gemini_eval as gemini_eval


class FakeModelsAPI:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def generate_content(self, *, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        if not self._responses:
            raise AssertionError("Unexpected extra generate_content call")
        return self._responses.pop(0)


def _fake_sdk(responses):
    models = FakeModelsAPI(responses)
    return SimpleNamespace(models=models)


def _fake_response(text, *, prompt_tokens=1320, output_tokens=120, thinking_tokens=500):
    return SimpleNamespace(
        text=text,
        usage_metadata=SimpleNamespace(
            prompt_token_count=prompt_tokens,
            candidates_token_count=output_tokens,
            thoughts_token_count=thinking_tokens,
        ),
    )


def _make_sample_dataset(tmp_path: Path, n_per_source: int = 3) -> Path:
    data_dir = tmp_path / "sample_dataset"
    img_dir = data_dir / "images"
    img_dir.mkdir(parents=True)
    for src in ("mathwriting", "im2latex"):
        rows = []
        for i in range(n_per_source):
            rel = f"images/{src}_{i}.png"
            Image.new("RGB", (64, 32), color=(255, 255, 255)).save(data_dir / rel)
            rows.append({
                "id": f"{src}-test-{i}",
                "source": src,
                "split": "test",
                "image": rel,
                "latex": f"x^{{{i}}} + {i}",
            })
        with open(data_dir / f"{src}_test.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    return data_dir


# ---------------------------------------------------------------------------
# 1. Model allow-list & thinking_level
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("model", ALLOWED_MODELS)
def test_allowed_models_accepted(model):
    assert validate_model(model) == model


@pytest.mark.parametrize(
    "bad_model",
    [
        "gemini-3-flash",
        "gemini-2.5-flash",
        "gemini-3.8-flash",
        "gemini-2.0-flash-lite",
        "gemini-4-flash",
        "gemini-4-argon",
        "models/gemini-4-hydrogen",
        "gpt-4o",
        "",
    ],
)
def test_disallowed_models_rejected(bad_model):
    with pytest.raises(ValueError, match="Unsupported Gemini model"):
        validate_model(bad_model)


def test_client_rejects_non_low_thinking_level():
    meter = CostMeter(max_usd=1.0)
    with pytest.raises(ValueError, match="thinking_level"):
        GeminiClient(
            "gemini-4-hydrogen",
            meter,
            thinking_level="high",
            sdk_client=_fake_sdk([]),
        )


# ---------------------------------------------------------------------------
# 2. Cost math & usage extraction
# ---------------------------------------------------------------------------

def test_model_prices_exact_match_roadmap():
    assert MODEL_PRICES_PER_M == {
        "gemini-4-hydrogen": {"input": 1.50, "output": 7.50},
        "gemini-4-neon": {"input": 3.00, "output": 15.00},
        "gemini-4-carbon": {"input": 4.00, "output": 20.00},
    }
    # Roadmap check: Hydrogen judge 1,470 in + (200 visible + 500 thinking) out = $0.007455
    assert calculate_cost_usd("gemini-4-hydrogen", 1470, 700) == pytest.approx(0.007455, rel=1e-9)
    # Roadmap check: Neon leaderboard 1,320 in + (120 visible + 2,000 thinking) out = $0.035760
    assert calculate_cost_usd("gemini-4-neon", 1320, 2120) == pytest.approx(0.035760, rel=1e-9)
    # Roadmap check: Carbon leaderboard 1,320 in + (120 visible + 2,000 thinking) out = $0.047680
    assert calculate_cost_usd("gemini-4-carbon", 1320, 2120) == pytest.approx(0.047680, rel=1e-9)


def test_thinking_billed_as_output_and_images_as_input():
    # Images at high resolution add 1,120 input tokens
    text_only = estimate_input_tokens("hello world", has_image=False, media_resolution="high")
    with_img = estimate_input_tokens("hello world", has_image=True, media_resolution="high")
    assert with_img - text_only == 1120

    # extract_usage adds thoughts_token_count into billed_output_tokens
    resp = _fake_response("x+1", prompt_tokens=1000, output_tokens=100, thinking_tokens=400)
    usage = extract_usage(resp)
    assert usage["input_tokens"] == 1000
    assert usage["output_tokens"] == 100
    assert usage["thinking_tokens"] == 400
    assert usage["billed_output_tokens"] == 500

    # Also supports total_thought_tokens attribute name
    resp2 = SimpleNamespace(
        usage_metadata={"prompt_token_count": 500, "candidates_token_count": 50, "total_thought_tokens": 250}
    )
    usage2 = extract_usage(resp2)
    assert usage2["billed_output_tokens"] == 300


def test_cost_meter_records_ledger_jsonl(tmp_path):
    ledger = tmp_path / "ledger.jsonl"
    meter = CostMeter(max_usd=1.0, ledger_path=ledger)
    entry = meter.record("gemini-4-hydrogen", input_tokens=1000, output_tokens=100, thinking_tokens=500, call_id="c1")
    assert entry["billed_output_tokens"] == 600
    expected = (1000 * 1.50 + 600 * 7.50) / 1_000_000.0
    assert entry["call_usd"] == pytest.approx(expected, abs=1e-8)
    assert meter.spent_usd == pytest.approx(expected, abs=1e-8)

    lines = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 1
    assert lines[0]["call_id"] == "c1"
    assert lines[0]["cumulative_usd"] == pytest.approx(expected, abs=1e-8)


# ---------------------------------------------------------------------------
# 3. Budget cap stops BEFORE overspend
# ---------------------------------------------------------------------------

def test_cap_stops_before_overspend_no_sdk_call():
    # Conservative estimate for one Hydrogen call with 2000 thinking tokens is ~$0.0176
    est = estimate_call_cost_usd("gemini-4-hydrogen", "transcribe", has_image=True, est_visible_output_tokens=120)
    # Set cap just below 2x est so the 1st call succeeds and the 2nd is blocked BEFORE calling SDK
    cap = est * 1.4
    sdk = _fake_sdk([
        _fake_response("x", prompt_tokens=1200, output_tokens=100, thinking_tokens=1500),
        _fake_response("y", prompt_tokens=1200, output_tokens=100, thinking_tokens=1500),
    ])
    meter = CostMeter(max_usd=cap)
    client = GeminiClient("gemini-4-hydrogen", meter, sdk_client=sdk)

    res1 = client.generate("transcribe", image=Image.new("RGB", (32, 32)))
    assert res1.text == "x"
    assert len(sdk.models.calls) == 1

    with pytest.raises(BudgetExceededError):
        client.generate("transcribe", image=Image.new("RGB", (32, 32)))
    # SDK was NOT called a second time
    assert len(sdk.models.calls) == 1
    assert meter.spent_usd <= cap


def test_cap_blocks_first_call_if_estimate_exceeds_max_usd():
    sdk = _fake_sdk([_fake_response("x")])
    meter = CostMeter(max_usd=0.001)
    client = GeminiClient("gemini-4-carbon", meter, sdk_client=sdk)

    with pytest.raises(BudgetExceededError):
        client.generate("transcribe", image=Image.new("RGB", (32, 32)))
    assert len(sdk.models.calls) == 0
    assert meter.spent_usd == 0.0


# ---------------------------------------------------------------------------
# 4. 50% and 80% warnings
# ---------------------------------------------------------------------------

def test_warnings_at_50_and_80_percent(caplog):
    logger = logging.getLogger("test_cost_meter_warnings")
    meter = CostMeter(max_usd=0.10, logger=logger)

    with caplog.at_level(logging.WARNING, logger="test_cost_meter_warnings"):
        # 20% ($0.02): Carbon output is $20/1M -> 1,000 output tokens = $0.02
        meter.record("gemini-4-carbon", input_tokens=0, output_tokens=1000)
        assert len(caplog.records) == 0

        # 50% ($0.05 total): +1,500 output tokens = +$0.03
        meter.record("gemini-4-carbon", input_tokens=0, output_tokens=1500)
        assert len(caplog.records) == 1
        assert "50%" in caplog.records[0].message

        # 60% ($0.06 total): should NOT re-warn 50%
        meter.record("gemini-4-carbon", input_tokens=0, output_tokens=500)
        assert len(caplog.records) == 1

        # 80% ($0.08 total): +1,000 output tokens = +$0.02
        meter.record("gemini-4-carbon", input_tokens=0, output_tokens=1000)
        assert len(caplog.records) == 2
        assert "80%" in caplog.records[1].message

        # 90% ($0.09 total): should NOT re-warn 80%
        meter.record("gemini-4-carbon", input_tokens=0, output_tokens=500)
        assert len(caplog.records) == 2


# ---------------------------------------------------------------------------
# 5. Dry-run makes NO calls (default behavior)
# ---------------------------------------------------------------------------

def test_dry_run_is_default_and_makes_no_calls(tmp_path, monkeypatch, capsys):
    data_dir = _make_sample_dataset(tmp_path, n_per_source=2)
    out_dir = tmp_path / "lb_out"
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    def _forbid_sdk():
        raise AssertionError("SDK client must never be constructed in dry-run mode")

    monkeypatch.setattr("mathocr.gemini._build_sdk_client", _forbid_sdk)

    # CLI default (no --execute, no --dry-run) must dry-run
    rc = gemini_eval.main([
        "leaderboard",
        "--data", str(data_dir),
        "--out", str(out_dir),
        "--model", "gemini-4-neon",
        "--limit", "2",
        "--max-usd", "5.0",
    ])
    assert rc == 0
    captured = capsys.readouterr()
    assert "[DRY RUN]" in captured.out
    assert "calls=4" in captured.out
    assert not (out_dir / "metrics.json").exists()

    # Judge dry-run
    preds = tmp_path / "preds.jsonl"
    preds.write_text(
        json.dumps({"id": "1", "ref": "x+1", "hyp": "x + 1"}) + "\n"
        + json.dumps({"id": "2", "ref": "x+1", "hyp": "x+2"}) + "\n",
        encoding="utf-8",
    )
    rc2 = gemini_eval.main([
        "judge",
        "--predictions", str(preds),
        "--out", str(tmp_path / "judge_out"),
        "--disagreements-only",
    ])
    assert rc2 == 0
    captured2 = capsys.readouterr()
    assert "[DRY RUN]" in captured2.out
    assert "calls=1" in captured2.out


# ---------------------------------------------------------------------------
# 6. API key never appears in output, logs, repr, or written files
# ---------------------------------------------------------------------------

def test_api_key_never_leaked(tmp_path, monkeypatch, capsys, caplog):
    sentinel = "SECRET_GEMINI_KEY_DO_NOT_LEAK_987654"
    monkeypatch.setenv("GEMINI_API_KEY", sentinel)

    # Mock google.genai.Client so _build_sdk_client reads env var without network
    fake_sdk = _fake_sdk([
        _fake_response("x^{0} + 0"),
        _fake_response('{"verdict": "equivalent", "reason": "same"}'),
    ])
    captured_keys = []

    class _FakeGenaiModule:
        @staticmethod
        def Client(api_key):
            captured_keys.append(api_key)
            return fake_sdk

    fake_google = SimpleNamespace(genai=_FakeGenaiModule)
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", _FakeGenaiModule)

    data_dir = _make_sample_dataset(tmp_path, n_per_source=1)
    out_lb = tmp_path / "out_lb"
    with caplog.at_level(logging.DEBUG):
        res = gemini_eval.run_leaderboard(
            data_dir=str(data_dir),
            out_dir=str(out_lb),
            model="gemini-4-hydrogen",
            sources=["im2latex"],
            limit=1,
            max_usd=1.0,
            no_compile=True,
            execute=True,
        )
    assert captured_keys == [sentinel]

    # Check repr of GeminiClient too
    client_repr = repr(GeminiClient("gemini-4-hydrogen", CostMeter(1.0), sdk_client=fake_sdk))
    assert sentinel not in client_repr

    # Check stdout, stderr, logs
    io_out = capsys.readouterr()
    assert sentinel not in io_out.out
    assert sentinel not in io_out.err
    assert sentinel not in caplog.text
    assert sentinel not in json.dumps(res)

    # Check every written file under out_lb
    for fp in out_lb.rglob("*"):
        if fp.is_file():
            assert sentinel not in fp.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 7. Refuses data/ outputs
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "bad_path",
    [
        "data",
        "data/gemini_out",
        "./data/manifests/labels.jsonl",
        "results/../data/sneaky",
        str(REPO_ROOT / "data" / "gemini_out"),
    ],
)
def test_refuses_data_output_paths(bad_path):
    with pytest.raises(ValueError, match="data/"):
        assert_not_under_data(bad_path)


def test_refuses_data_output_in_cwd_and_cli(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="data/"):
        assert_not_under_data(tmp_path / "data" / "train_labels.jsonl")
    with pytest.raises(ValueError, match="data/"):
        CostMeter(max_usd=1.0, ledger_path="data/ledger.jsonl")

    data_dir = _make_sample_dataset(tmp_path, n_per_source=1)
    with pytest.raises(ValueError, match="data/"):
        gemini_eval.run_leaderboard(
            data_dir=str(data_dir),
            out_dir="data/pseudo_labels",
            execute=False,
        )
    with pytest.raises(ValueError, match="data/"):
        gemini_eval.run_leaderboard(
            data_dir=str(data_dir),
            out_dir=str(tmp_path / "ok_out"),
            ledger_path="data/ledger.jsonl",
            execute=False,
        )

    preds = tmp_path / "preds.jsonl"
    preds.write_text(json.dumps({"id": "1", "ref": "a", "hyp": "a"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="data/"):
        gemini_eval.run_judge(
            predictions_path=str(preds),
            out_dir="data/judge_out",
            execute=False,
        )


# ---------------------------------------------------------------------------
# 8. End-to-end mocked leaderboard & judge execution
# ---------------------------------------------------------------------------

def test_leaderboard_execute_metrics_and_table_shape(tmp_path):
    data_dir = _make_sample_dataset(tmp_path, n_per_source=2)
    out_dir = tmp_path / "results_neon"
    sdk = _fake_sdk([
        _fake_response("x^{0} + 0"),
        _fake_response("x^{1} + 2"),  # mismatch
        _fake_response("x^{0} + 0"),
        _fake_response("x^{1} + 1"),
    ])

    result = gemini_eval.run_leaderboard(
        data_dir=str(data_dir),
        out_dir=str(out_dir),
        model="gemini-4-neon",
        limit=2,
        max_usd=5.0,
        no_compile=True,
        execute=True,
        sdk_client=sdk,
    )

    assert len(sdk.models.calls) == 4
    # Confirm thinking_level=low was sent (supports both raw string and ThinkingLevel enum)
    cfg = sdk.models.calls[0]["config"]
    if isinstance(cfg, dict):
        tl = cfg["thinking_config"]["thinking_level"]
    else:
        tl = cfg.thinking_config.thinking_level
    assert str(getattr(tl, "value", tl)).lower() == "low"

    metrics_path = out_dir / "metrics.json"
    assert metrics_path.exists()
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert set(metrics.keys()) == {"im2latex", "mathwriting"}
    for src_m in metrics.values():
        for key in ("n", "exact_match", "render_match", "within_1_token", "cer", "bleu4", "seconds_per_image"):
            assert key in src_m
    assert metrics["im2latex"]["exact_match"] == pytest.approx(0.5)
    assert metrics["mathwriting"]["exact_match"] == pytest.approx(1.0)
    assert "| source | n | exact_match | render_match | within_1_token | cer | bleu4 | compile_rate | seconds_per_image |" in result["table"]
    assert (out_dir / "cost_ledger.jsonl").exists()


def test_judge_execute_agreement_stats(tmp_path):
    preds = tmp_path / "preds.jsonl"
    rows = [
        {"id": "1", "source": "im2latex", "ref": r"\frac{1}{2}", "hyp": r"\frac{1}{2}"},
        {"id": "2", "source": "im2latex", "ref": r"\frac{1}{2}", "hyp": r"1/2"},
        {"id": "3", "source": "im2latex", "ref": "x+1", "hyp": "x-1"},
        {"id": "4", "source": "im2latex", "ref": "a+b", "hyp": "a?"},
    ]
    preds.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    sdk = _fake_sdk([
        _fake_response('{"verdict": "equivalent", "reason": "same fraction"}'),
        _fake_response('{"verdict": "not_equivalent", "reason": "sign differs"}'),
        _fake_response('{"verdict": "uncertain", "reason": "ambiguous symbol"}'),
    ])
    out_dir = tmp_path / "judge_out"
    res = gemini_eval.run_judge(
        predictions_path=str(preds),
        out_dir=str(out_dir),
        model="gemini-4-hydrogen",
        disagreements_only=True,
        max_usd=1.0,
        execute=True,
        sdk_client=sdk,
    )

    stats = res["stats"]
    assert stats["total"] == 4
    assert stats["skipped_exact"] == 1
    assert stats["judged"] == 3
    assert stats["equivalent"] == 1
    assert stats["not_equivalent"] == 1
    assert stats["uncertain"] == 1
    assert stats["disagreements_recovered"] == 1
    assert stats["effective_equivalent_rate"] == pytest.approx(0.5)
    assert (out_dir / "judge_verdicts.jsonl").exists()
    assert (out_dir / "judge_metrics.json").exists()
