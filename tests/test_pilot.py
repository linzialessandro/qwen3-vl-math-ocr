"""Unit tests for the v2 Qwen3-VL-4B QLoRA pilot preset, data slice, gate, and session script."""
import json
import os
import re
import shutil
import subprocess
import sys

import pytest
from PIL import Image

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import pilot_gate  # noqa: E402
import train as train_mod  # noqa: E402
from mathocr.prompt import prepare_image  # noqa: E402

SPACED_ENV_RE = re.compile(r"\\(?:begin|end)\s*\{\s*[A-Za-z]\s+[A-Za-z]")


def test_v1_defaults_untouched():
    a = train_mod.parse_args(["--data", "/tmp/d", "--out", "/tmp/o"])
    assert a.preset is None
    assert a.model == "Qwen/Qwen3-VL-2B-Instruct"
    assert a.unsloth is False
    assert a.load_in_4bit is False
    assert a.finetune_vision is False
    assert a.lora_r == 16
    assert a.batch_size == 8
    assert a.grad_accum == 2
    assert a.max_pixels is None
    assert a.save_every_minutes is None
    assert a.repair_targets is False
    assert a.max_steps == 3000


def test_pilot_4b_preset_flags_and_overrides():
    a = train_mod.parse_args(["--data", "/tmp/d", "--out", "/tmp/o", "--preset", "pilot-4b"])
    assert a.model == "unsloth/Qwen3-VL-4B-Instruct-unsloth-bnb-4bit"
    assert a.unsloth is True
    assert a.load_in_4bit is True
    assert a.finetune_vision is True
    assert a.lora_r == 32
    assert a.precision == "auto"
    assert a.batch_size * a.grad_accum == 16
    assert a.batch_size in (1, 2)
    assert a.max_pixels == 448 * 448
    assert a.save_every_minutes == 10.0
    assert a.repair_targets is True
    assert a.mix == ["mathwriting=8000", "crohme2019=4000", "im2latex=4000"]
    assert a.max_steps == train_mod.pilot_steps_for_throughput(1.3) == 244

    # Explicit --model override
    b = train_mod.parse_args([
        "--data", "/tmp/d", "--out", "/tmp/o", "--preset", "pilot-4b",
        "--model", "Qwen/Qwen3-VL-4B-Instruct",
    ])
    assert b.model == "Qwen/Qwen3-VL-4B-Instruct"

    # OOM fallback to 384*384, batch 1 x grad-accum 16
    c = train_mod.parse_args([
        "--data", "/tmp/d", "--out", "/tmp/o", "--preset", "pilot-4b", "--oom-fallback",
    ])
    assert c.max_pixels == 384 * 384
    assert c.batch_size == 1
    assert c.grad_accum == 16

    # Smoke mode (30 steps)
    d = train_mod.parse_args([
        "--data", "/tmp/d", "--out", "/tmp/o", "--preset", "pilot-4b", "--pilot-smoke",
    ])
    assert d.max_steps == 30

    # Measured throughput scales max_steps cleanly
    e = train_mod.parse_args([
        "--data", "/tmp/d", "--out", "/tmp/o", "--preset", "pilot-4b",
        "--measured-ex-per-sec", "2.0",
    ])
    assert e.max_steps == 375


def test_precision_selection_without_cuda():
    # T4 (compute capability 7.5) selects fp16 (use_bf16 == False)
    assert train_mod.use_bf16("auto", cuda=True, capability=(7, 5)) is False
    # L4 / A100 (compute capability >= 8) selects bf16
    assert train_mod.use_bf16("auto", cuda=True, capability=(8, 9)) is True
    assert train_mod.use_bf16("auto", cuda=True, capability=(8, 0)) is True
    # CPU never uses bf16
    assert train_mod.use_bf16("auto", cuda=False, capability=(8, 9)) is False
    # Explicit fp16 overrides Ampere
    assert train_mod.use_bf16("fp16", cuda=True, capability=(8, 9)) is False


def test_verify_model_repo_missing_raises_clear_error(tmp_path):
    # Local directory always passes
    train_mod.verify_model_repo(str(tmp_path))

    class FakeApi:
        def model_info(self, repo_id):
            raise Exception(f"404 Client Error: Repository Not Found for url: {repo_id}")

    with pytest.raises(RuntimeError, match="--model"):
        train_mod.verify_model_repo("unsloth/nonexistent-repo-4b", api=FakeApi())


def test_prepare_image_max_pixels():
    big = Image.new("RGB", (768, 768), "white")
    out_448 = prepare_image(big, max_pixels=448 * 448)
    assert out_448.width * out_448.height <= 448 * 448
    out_384 = prepare_image(big, max_pixels=384 * 384)
    assert out_384.width * out_384.height <= 384 * 384
    out_default = prepare_image(big)
    assert out_default.size == (768, 768)


def test_pilot_slice_deterministic_stratified_and_non_spaced(tmp_path):
    # Synthetic fixture scaled 1:1000 of 8k/4k/4k -> 8/4/4 (from pools of 12/8/8)
    pools = {"mathwriting": 12, "crohme2019": 8, "im2latex": 8}
    raw_bad = r"[ \begin { m a t r i x } 1 & 0 \\ 0 & 1 \end { m a t r i x } ]"
    for src, count in pools.items():
        img_dir = tmp_path / "images" / src / "train"
        img_dir.mkdir(parents=True)
        with open(tmp_path / f"{src}_train.jsonl", "w") as f:
            for i in range(count):
                rel = f"images/{src}/train/{i}.png"
                Image.new("RGB", (32, 16), "white").save(tmp_path / rel)
                norm = raw_bad if i % 2 == 0 else r"\frac { 1 } { 2 }"
                f.write(json.dumps({
                    "id": f"{src}_{i}",
                    "source": src,
                    "split": "train",
                    "image": rel,
                    "latex": norm,
                    "latex_norm": norm,
                }) + "\n")

    mix = ["mathwriting=8", "crohme2019=4", "im2latex=4"]
    s1 = train_mod.load_mix(str(tmp_path), "train", mix, seed=train_mod.PILOT_SEED)
    s2 = train_mod.load_mix(str(tmp_path), "train", mix, seed=train_mod.PILOT_SEED)

    # Deterministic
    assert [r["id"] for r in s1] == [r["id"] for r in s2]
    assert len(s1) == 16
    # Stratified counts match 8:4:4
    counts = {}
    for r in s1:
        counts[r["source"]] = counts.get(r["source"], 0) + 1
    assert counts == {"mathwriting": 8, "crohme2019": 4, "im2latex": 4}

    # Pilot Pairs repairs spaced environment targets without touching v1 JSONLs on disk
    ds = train_mod.Pairs(str(tmp_path), s1, target="latex_norm", repair_targets=True)
    repaired_targets = [ds[i]["latex"] for i in range(len(ds))]
    assert any(r"\begin{matrix}" in t for t in repaired_targets)
    assert not any(SPACED_ENV_RE.search(t) for t in repaired_targets)

    # Raw JSONL on disk remains untouched
    raw_disk = (tmp_path / "mathwriting_train.jsonl").read_text()
    assert r"\begin { m a t r i x }" in raw_disk


def _write_preds(pred_dir, mw_em_ratio=0.5, bad_compile_source=None):
    os.makedirs(pred_dir, exist_ok=True)
    for src in pilot_gate.REQUIRED_SOURCES:
        rows = []
        n = 10
        for i in range(n):
            ref = r"\frac{1}{2}"
            if src == "mathwriting":
                hyp = ref if i < int(round(n * mw_em_ratio)) else r"\frac{1}{3}"
            else:
                hyp = ref
            if src == bad_compile_source and i == 0:
                hyp = r"\begin { m a t r i x } 1 \end { m a t r i x }"
            rows.append({"id": str(i), "source": src, "ref": ref, "hyp": hyp})
        with open(os.path.join(pred_dir, f"{src}.jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")


def test_pilot_gate_pass_and_fail_cases(tmp_path, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda _bin: "/usr/bin/pdflatex")
    fake_compile = lambda hyps: sum(not SPACED_ENV_RE.search(h) for h in hyps) / len(hyps)

    # PASS: MathWriting EM = 0.50 >= 0.485, all 4 compile = 1.0 >= 0.99
    d_pass = tmp_path / "pass"
    _write_preds(str(d_pass), mw_em_ratio=0.5)
    rep = pilot_gate.evaluate_gate(str(d_pass), compile_fn=fake_compile)
    assert rep["verdict"] == "PASS"
    assert rep["passed"] is True
    assert rep["mathwriting_exact_match"] == pytest.approx(0.5)
    assert all(rep["raw_compile_rates"][s] == pytest.approx(1.0) for s in pilot_gate.REQUIRED_SOURCES)
    assert (d_pass / "pilot_gate.json").is_file()

    # FAIL: MathWriting EM = 0.40 < 0.485
    d_low_em = tmp_path / "low_em"
    _write_preds(str(d_low_em), mw_em_ratio=0.4)
    rep_em = pilot_gate.evaluate_gate(str(d_low_em), compile_fn=fake_compile)
    assert rep_em["verdict"] == "FAIL"
    assert any("mathwriting exact match" in f for f in rep_em["failures"])

    # FAIL: compile rate < 0.99 on one set
    d_bad_tex = tmp_path / "bad_tex"
    _write_preds(str(d_bad_tex), mw_em_ratio=0.6, bad_compile_source="im2latex")
    rep_tex = pilot_gate.evaluate_gate(str(d_bad_tex), compile_fn=fake_compile)
    assert rep_tex["verdict"] == "FAIL"
    assert any("im2latex raw compile rate" in f for f in rep_tex["failures"])

    # FAIL: missing test set JSONL
    d_missing = tmp_path / "missing"
    _write_preds(str(d_missing), mw_em_ratio=0.6)
    os.remove(d_missing / "crohme2023.jsonl")
    rep_miss = pilot_gate.evaluate_gate(str(d_missing), compile_fn=fake_compile)
    assert rep_miss["verdict"] == "FAIL"
    assert any("crohme2023.jsonl" in f for f in rep_miss["failures"])


def test_pilot_gate_refuses_pass_without_pdflatex(tmp_path, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda _bin: None)
    d = tmp_path / "no_tex"
    _write_preds(str(d), mw_em_ratio=1.0)
    rep = pilot_gate.evaluate_gate(str(d))
    assert rep["verdict"] == "FAIL"
    assert rep["passed"] is False
    assert rep["pdflatex_available"] is False
    assert any("pdflatex" in f for f in rep["failures"])


def test_pilot_gate_predict_cmd_builder():
    cmd = pilot_gate.build_predict_cmd(
        data="/content/data",
        out="/content/pred-pilot",
        adapter="/content/ckpt-pilot/adapter",
    )
    assert "--model" in cmd and pilot_gate.PILOT_MODEL in cmd
    assert "--adapter" in cmd and "/content/ckpt-pilot/adapter" in cmd
    assert "--limit" in cmd and "250" in cmd
    assert "--unsloth" in cmd and "--load-in-4bit" in cmd
    assert "--max-pixels" in cmd and str(448 * 448) in cmd
    for src in pilot_gate.REQUIRED_SOURCES:
        assert src in cmd


def test_session_sh_syntax_and_pilot_modes():
    sh_path = os.path.join(ROOT, "colab", "session.sh")
    r = subprocess.run(["bash", "-n", sh_path], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    text = open(sh_path).read()
    for mode in ("pilot-smoke)", "pilot-train)", "pilot-eval|eval-pilot)"):
        assert mode in text
