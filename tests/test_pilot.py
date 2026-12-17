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
    assert train_mod.PILOT_TRAIN_SESSIONS == 6
    assert train_mod.pilot_steps_for_throughput(1.3, sessions=1) == 122
    assert a.max_steps == train_mod.pilot_steps_for_throughput(1.3) == 731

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

    # Measured throughput scales max_steps cleanly across 6 sessions
    e = train_mod.parse_args([
        "--data", "/tmp/d", "--out", "/tmp/o", "--preset", "pilot-4b",
        "--measured-ex-per-sec", "2.0",
    ])
    assert e.max_steps == 1125


def test_pilot_cu_budget_arithmetic_within_7_cu_cap():
    t4_rate_cu_per_h = 1.5
    train_session_cu = (35.0 / 60.0) * t4_rate_cu_per_h
    eval_session_cu = (25.0 / 60.0) * t4_rate_cu_per_h
    assert train_session_cu == pytest.approx(0.875)
    assert eval_session_cu == pytest.approx(0.625)
    # 6 train sessions (inline smoke in session 1) + 1 final eval session
    total_train_cu = train_mod.PILOT_TRAIN_SESSIONS * train_session_cu
    total_cu = total_train_cu + eval_session_cu
    assert total_train_cu == pytest.approx(5.25)
    assert total_cu == pytest.approx(5.875)
    assert total_cu <= 7.0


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
    for mode in ("pilot-smoke)", "pilot-train)", "pilot-mid-eval)", "pilot-eval|eval-pilot)"):
        assert mode in text
    for gpu in ("H100", "A100", "G4", "L4", "T4"):
        assert gpu in text

    usage_sh = os.path.join(ROOT, "colab", "bin", "colab_usage.sh")
    r2 = subprocess.run(["bash", "-n", usage_sh], capture_output=True, text=True)
    assert r2.returncode == 0, r2.stderr


def test_deterministic_order_pure_function_of_seed_and_resume_offset(tmp_path):
    # Write the same synthetic records in two different input file orders;
    # load_mix must produce the exact same order for the same seed.
    d1 = tmp_path / "order_a"
    d2 = tmp_path / "order_b"
    d1.mkdir()
    d2.mkdir()
    rows = [
        {"id": f"mw_{i:02d}", "source": "mathwriting", "image": f"img/{i}.png", "latex": f"x_{i}", "latex_norm": f"x_{i}"}
        for i in range(12)
    ]
    with open(d1 / "mathwriting_train.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with open(d2 / "mathwriting_train.jsonl", "w") as f:
        for r in reversed(rows):
            f.write(json.dumps(r) + "\n")

    m1 = train_mod.load_mix(str(d1), "train", ["mathwriting=12"], seed=train_mod.PILOT_SEED)
    m2 = train_mod.load_mix(str(d2), "train", ["mathwriting=12"], seed=train_mod.PILOT_SEED)
    m_diff = train_mod.load_mix(str(d1), "train", ["mathwriting=12"], seed=train_mod.PILOT_SEED + 1)

    assert [r["id"] for r in m1] == [r["id"] for r in m2]
    assert [r["id"] for r in m1] != [r["id"] for r in m_diff]

    # Resume at step K=2 with effective_batch=4 starts at offset 8 without repeating 0..7
    eff_batch = 4
    full_order = list(train_mod.ResumableSampler(len(m1), start_offset=0, seed=train_mod.PILOT_SEED))
    assert full_order == list(range(12))

    step_k = 2
    resumed_sampler = train_mod.ResumableSampler(len(m1), start_offset=step_k * eff_batch, seed=train_mod.PILOT_SEED)
    assert len(resumed_sampler) == 12 - 8
    resumed_order = list(resumed_sampler)
    assert resumed_order == [8, 9, 10, 11]
    assert resumed_order == train_mod.resumable_indices(len(m1), start_step=step_k, effective_batch=eff_batch, seed=train_mod.PILOT_SEED)
    assert set(full_order[: step_k * eff_batch]).isdisjoint(resumed_order)

    # Second epoch on resumed sampler is deterministic and covers all examples
    next_epoch = list(resumed_sampler)
    assert sorted(next_epoch) == list(range(12))


def test_hardware_aware_pilot_preset_and_cross_gpu_resume_portability(tmp_path):
    # Ampere+ (L4 cc 8.9 / A100 cc 8.0 / H100 cc 9.0) gets bf16 and larger batch/max_pixels
    argv = ["--data", "/tmp/d", "--out", "/tmp/o", "--preset", "pilot-4b"]
    a_l4 = train_mod.parse_args(argv)
    prof_l4 = train_mod.apply_pilot_hardware_profile(a_l4, argv=argv, cuda=True, capability=(8, 9), device_name="NVIDIA L4")
    assert prof_l4["tier"] == "ampere_plus"
    assert prof_l4["bf16"] is True
    assert a_l4.batch_size == 4 and a_l4.grad_accum == 4
    assert a_l4.batch_size * a_l4.grad_accum == 16
    assert a_l4.max_pixels == 512 * 512

    # T4 (cc 7.5) stays fp16, 2x8, 448x448
    a_t4 = train_mod.parse_args(argv)
    prof_t4 = train_mod.apply_pilot_hardware_profile(a_t4, argv=argv, cuda=True, capability=(7, 5), device_name="Tesla T4")
    assert prof_t4["tier"] == "t4_fp16"
    assert prof_t4["bf16"] is False
    assert a_t4.batch_size == 2 and a_t4.grad_accum == 8
    assert a_t4.batch_size * a_t4.grad_accum == 16
    assert a_t4.max_pixels == 448 * 448

    # Explicit CLI overrides win over hardware profile
    argv_override = argv + ["--batch-size", "1", "--grad-accum", "16", "--max-pixels", "147456"]
    a_ov = train_mod.parse_args(argv_override)
    train_mod.apply_pilot_hardware_profile(a_ov, argv=argv_override, cuda=True, capability=(8, 9), device_name="NVIDIA L4")
    assert a_ov.batch_size == 1 and a_ov.grad_accum == 16 and a_ov.max_pixels == 147456

    # Checkpoint pack payload does not encode source GPU or fixed precision
    sys.path.insert(0, os.path.join(ROOT, "colab"))
    import ckpt_pack  # noqa: E402

    ckpt_root = tmp_path / "ckpt-pilot"
    ck = ckpt_root / "checkpoint-122"
    ck.mkdir(parents=True)
    (ck / "trainer_state.json").write_text(json.dumps({"global_step": 122}))
    (ck / "adapter_config.json").write_text(json.dumps({"r": 32}))
    pack_out = tmp_path / "pack"
    meta = ckpt_pack.pack(str(ckpt_root), str(pack_out))
    meta_str = json.dumps(meta).lower()
    for forbidden in ("t4", "l4", "a100", "h100", "fp16", "bf16"):
        assert forbidden not in meta_str
    assert meta["name"] == "checkpoint-122"
    assert train_mod.checkpoint_step(str(ck)) == 122

    # Auto precision on resume is purely a function of the *current* device
    assert train_mod.use_bf16("auto", cuda=True, capability=(7, 5)) is False
    assert train_mod.use_bf16("auto", cuda=True, capability=(8, 9)) is True


def test_mid_pilot_n100_mathwriting_only(tmp_path, monkeypatch):
    # Write 130 MathWriting rows only (no crohme2019/crohme2023/im2latex files)
    pred_dir = tmp_path / "mid_pred"
    pred_dir.mkdir()
    rows = []
    for i in range(130):
        ref = r"\frac{1}{2}"
        # First 100 rows: 48 exact matches (48% >= 47% -> CONTINUE); rows 100..129 all wrong
        hyp = ref if i < 48 else r"\frac{1}{3}"
        rows.append({"id": str(i), "source": "mathwriting", "ref": ref, "hyp": hyp})
    with open(pred_dir / "mathwriting.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    # Works without pdflatex (compile rate optional for mid-pilot)
    monkeypatch.setattr(shutil, "which", lambda _bin: None)
    rep = pilot_gate.evaluate_mid_pilot(str(pred_dir))
    assert rep["n_scored"] == 100
    assert rep["source"] == "mathwriting"
    assert rep["mathwriting_exact_match"] == pytest.approx(0.48)
    assert rep["decision"] == "CONTINUE"
    assert rep["raw_compile_rate"] is None
    assert (pred_dir / "mid_pilot_gate.json").is_file()

    # Also computes compile rate when pdflatex is present, and flags STOP_EARLY below 45%
    monkeypatch.setattr(shutil, "which", lambda _bin: "/usr/bin/pdflatex")
    pred_low = tmp_path / "mid_low"
    pred_low.mkdir()
    with open(pred_low / "mathwriting.jsonl", "w") as f:
        for i in range(100):
            ref = r"\frac{1}{2}"
            hyp = ref if i < 42 else r"\frac{1}{3}"
            f.write(json.dumps({"id": str(i), "source": "mathwriting", "ref": ref, "hyp": hyp}) + "\n")
    rep_low = pilot_gate.evaluate_mid_pilot(str(pred_low), compile_fn=lambda hyps: 1.0)
    assert rep_low["n_scored"] == 100
    assert rep_low["decision"] == "STOP_EARLY"
    assert rep_low["raw_compile_rate"] == pytest.approx(1.0)

    # build_predict_cmd with mid_pilot=True targets mathwriting only and limit=100
    cmd = pilot_gate.build_predict_cmd(data="/content/data", out="/content/pred-mid", mid_pilot=True)
    assert "--limit" in cmd and "100" in cmd
    src_idx = cmd.index("--sources")
    assert cmd[src_idx + 1] == "mathwriting"
    assert "im2latex" not in cmd


def test_colab_usage_helper_stubbed_and_redacts_secrets(tmp_path):
    usage_sh = os.path.join(ROOT, "colab", "bin", "colab_usage.sh")

    # Fails clearly when `colab` is not on PATH
    empty_bin = tmp_path / "empty_bin"
    empty_bin.mkdir()
    env_missing = {"PATH": f"{empty_bin}:/usr/bin:/bin"}
    r_miss = subprocess.run(["bash", usage_sh], env=env_missing, capture_output=True, text=True)
    assert r_miss.returncode != 0
    assert "colab" in r_miss.stderr.lower()

    # Stubbed `colab` on PATH: keeps balance/rate, strips token/email/config/account_id
    stub_bin = tmp_path / "stub_bin"
    stub_bin.mkdir()
    stub = stub_bin / "colab"
    stub.write_text(
        "#!/bin/sh\n"
        "cat <<'EOF'\n"
        "Email: secret.user@example.com\n"
        "Config: /home/box/.config/colab/credentials.json\n"
        "OAuth Token: ya29.SUPER_SECRET_TOKEN\n"
        "Account ID: 999888777\n"
        "Compute Units balance: 42.50 CU\n"
        "Current burn rate: 1.50 CU/h\n"
        "EOF\n"
    )
    os.chmod(stub, 0o755)
    env_stub = {"PATH": f"{stub_bin}:/usr/bin:/bin"}
    r_ok = subprocess.run(["bash", usage_sh], env=env_stub, capture_output=True, text=True)
    assert r_ok.returncode == 0, r_ok.stderr
    assert "42.50" in r_ok.stdout
    assert "1.50" in r_ok.stdout
    for secret in ("secret.user@example.com", "credentials.json", "ya29.SUPER_SECRET_TOKEN", "999888777"):
        assert secret not in r_ok.stdout
        assert secret not in r_ok.stderr


def test_set_image_processor_max_pixels():
    class ReadOnlyWithSize:
        def __init__(self):
            self.size = {"shortest_edge": 3136, "longest_edge": 100000}

        @property
        def max_pixels(self):
            return self.size["longest_edge"]

    ro = ReadOnlyWithSize()
    train_mod.set_image_processor_max_pixels(ro, 448 * 448)
    assert ro.size == {"shortest_edge": 3136, "longest_edge": 448 * 448}
    assert ro.max_pixels == 448 * 448

    class Writable:
        def __init__(self):
            self.max_pixels = 100000
            self.size = {"shortest_edge": 3136, "longest_edge": 100000}

    wr = Writable()
    train_mod.set_image_processor_max_pixels(wr, 384 * 384)
    assert wr.max_pixels == 384 * 384
    assert wr.size == {"shortest_edge": 3136, "longest_edge": 100000}

    class ReadOnlyNoSize:
        @property
        def max_pixels(self):
            return 100000

    class ReadOnlyOtherSize:
        def __init__(self):
            self.size = {"shortest_edge": 3136}

        @property
        def max_pixels(self):
            return 100000

    train_mod.set_image_processor_max_pixels(ReadOnlyNoSize(), 448 * 448)
    ro_other = ReadOnlyOtherSize()
    train_mod.set_image_processor_max_pixels(ro_other, 448 * 448)
    assert ro_other.size == {"shortest_edge": 3136}


def _limit_of(cmd):
    return cmd[cmd.index("--limit") + 1]


def test_mid_pilot_predict_explicit_limit_wins(monkeypatch):
    calls = []
    monkeypatch.setattr(pilot_gate.subprocess, "run", lambda cmd, check: calls.append(cmd))
    base = ["predict", "--data", "/d", "--out", "/o"]

    pilot_gate.main(base + ["--mid-pilot"])
    assert _limit_of(calls[-1]) == "100"

    pilot_gate.main(base + ["--mid-pilot", "--limit", "250"])
    assert _limit_of(calls[-1]) == "250"

    pilot_gate.main(base + ["--mid-pilot", "--limit", "40"])
    assert _limit_of(calls[-1]) == "40"

    cmd = pilot_gate.build_predict_cmd(data="/d", out="/o", mid_pilot=True, limit=250)
    assert _limit_of(cmd) == "250"
    cmd = pilot_gate.build_predict_cmd(data="/d", out="/o", mid_pilot=True)
    assert _limit_of(cmd) == "100"


def _sources_of(cmd):
    i = cmd.index("--sources") + 1
    out = []
    while i < len(cmd) and not cmd[i].startswith("--"):
        out.append(cmd[i])
        i += 1
    return out


def test_pilot_predict_runs_one_source_per_call_mathwriting_first(monkeypatch):
    calls = []
    monkeypatch.setattr(pilot_gate.subprocess, "run", lambda cmd, check: calls.append(cmd))
    base = ["predict", "--data", "/d", "--out", "/o"]

    pilot_gate.main(base)
    assert [_sources_of(c) for c in calls] == [["mathwriting"], ["crohme2019"], ["crohme2023"], ["im2latex"]]
    assert all(_limit_of(c) == "250" for c in calls)

    calls.clear()
    pilot_gate.main(base + ["--sources", "im2latex", "mathwriting"])
    assert [_sources_of(c) for c in calls] == [["im2latex"], ["mathwriting"]]

    calls.clear()
    pilot_gate.main(base + ["--mid-pilot", "--limit", "250"])
    assert [_sources_of(c) for c in calls] == [["mathwriting"]]


def _fake_runtime(tmp_path):
    """Copy session.sh with /content redirected to tmp_path and stub the data pull and predict."""
    root = tmp_path / "content"
    repo = root / "qwen3-vl-math-ocr"
    (repo / "scripts").mkdir(parents=True)
    (root / ".installed").touch()
    log = tmp_path / "calls.log"
    for name in ("hub_data.py", "pilot_gate.py"):
        (repo / "scripts" / name).write_text(
            "import sys\n"
            f"open({str(log)!r}, 'a').write({name!r} + ' ' + ' '.join(sys.argv[1:]) + '\\n')\n"
        )
    script = tmp_path / "session.sh"
    script.write_text(open(os.path.join(ROOT, "colab", "session.sh")).read().replace("/content", str(root)))
    return script, root, log


def _run_session(script, **env):
    e = dict(os.environ)
    shim = script.parent / "shim"
    shim.mkdir(exist_ok=True)
    link = shim / "python"
    if not link.exists():
        link.symlink_to(sys.executable)
    e["PATH"] = f"{shim}:{e['PATH']}"
    e.pop("ADAPTER", None)
    e.pop("SOURCES", None)
    e.update(env)
    return subprocess.run(["bash", str(script), "pilot-eval"], env=e, capture_output=True, text=True)


def test_session_pilot_eval_defaults_adapter_and_passes_sources(tmp_path):
    script, root, log = _fake_runtime(tmp_path)
    adapter = root / "ckpt-pilot" / "adapter"
    adapter.mkdir(parents=True)

    r = _run_session(script)
    assert r.returncode == 0, r.stderr
    assert "PILOT_EVAL_STARTED" in r.stdout
    subprocess.run(["sleep", "0.5"])
    calls = log.read_text()
    assert f"--adapter {adapter}" in calls
    assert "--sources" not in calls

    log.write_text("")
    r = _run_session(script, SOURCES="im2latex mathwriting")
    assert r.returncode == 0, r.stderr
    subprocess.run(["sleep", "0.5"])
    assert "--sources im2latex mathwriting" in log.read_text()


def test_session_pilot_eval_fails_loudly_without_adapter(tmp_path):
    script, root, log = _fake_runtime(tmp_path)
    r = _run_session(script)
    assert r.returncode != 0
    assert "adapter not found" in r.stderr
    assert "PILOT_EVAL_STARTED" not in r.stdout

    r = _run_session(script, ADAPTER=str(tmp_path / "missing"))
    assert r.returncode != 0
    assert "adapter not found" in r.stderr
