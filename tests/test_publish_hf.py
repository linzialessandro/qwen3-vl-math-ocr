"""Offline unit tests for scripts/publish_hf.py (no GPU, no network, mocked HF Hub)."""
import json
import os
import subprocess
import sys
import types

import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import publish_hf  # noqa: E402


WINNING_METRICS = {
    "crohme2019": {
        "n": 250,
        "exact_match": 0.64,
        "render_match": 0.72,
        "cer": 0.09,
        "compile_rate": 0.99,
    },
    "crohme2023": {
        "n": 250,
        "exact_match": 0.60,
        "render_match": 0.68,
        "cer": 0.08,
        "compile_rate": 0.99,
    },
    "im2latex": {
        "n": 250,
        "exact_match": 0.73,
        "render_match": 0.80,
        "cer": 0.07,
        "compile_rate": 0.96,
    },
    "mathwriting": {
        "n": 250,
        "exact_match": 0.41,
        "render_match": 0.55,
        "cer": 0.14,
        "compile_rate": 0.97,
    },
}

BASELINES = {
    "qwen3_vl_2b_zero_shot": {
        "crohme2019": {"n": 100, "exact_match": 0.53},
        "crohme2023": {"n": 100, "exact_match": 0.55},
        "im2latex": {"n": 100, "exact_match": 0.52},
        "mathwriting": {"n": 100, "exact_match": 0.32},
    },
    "pix2tex": {
        "crohme2019": {"n": 100, "exact_match": 0.0},
        "crohme2023": {"n": 100, "exact_match": 0.0},
        "im2latex": {"n": 100, "exact_match": 0.49},
        "mathwriting": {"n": 100, "exact_match": 0.0},
    },
}


def _make_release_fixture(tmp_path, metrics=None):
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text("{}", encoding="utf-8")

    gguf_dir = tmp_path / "gguf"
    gguf_dir.mkdir()
    (gguf_dir / "qwen3-vl-math-ocr-Q4_K_M.gguf").write_bytes(b"GGUF-q4")
    (gguf_dir / "qwen3-vl-math-ocr-Q8_0.gguf").write_bytes(b"GGUF-q8")
    (gguf_dir / "qwen3-vl-math-ocr-mmproj-f16.gguf").write_bytes(b"GGUF-mmproj")

    metrics_path = tmp_path / "metrics.json"
    metrics_path.write_text(json.dumps(metrics or WINNING_METRICS), encoding="utf-8")

    baselines_path = tmp_path / "baselines.json"
    baselines_path.write_text(json.dumps(BASELINES), encoding="utf-8")

    return adapter_dir, gguf_dir, metrics_path, baselines_path


def test_dry_run_is_default_and_prints_all_planned_actions(tmp_path, capsys, monkeypatch):
    adapter_dir, gguf_dir, metrics_path, baselines_path = _make_release_fixture(tmp_path)
    secret_token = "hf_SUPER_SECRET_DRY_RUN_TOKEN_12345"
    monkeypatch.setenv("HF_TOKEN", secret_token)

    rc = publish_hf.main([
        "--user", "linzialessandro",
        "--name", "qwen3-vl-math-ocr",
        "--adapter-dir", str(adapter_dir),
        "--gguf-dir", str(gguf_dir),
        "--metrics", str(metrics_path),
        "--baselines", str(baselines_path),
    ])
    assert rc == 0
    captured = capsys.readouterr()
    out = captured.out + captured.err

    assert "private" in out
    assert "linzialessandro/qwen3-vl-math-ocr" in out
    assert "linzialessandro/qwen3-vl-math-ocr-GGUF" in out
    assert "qwen3-vl-math-ocr-Q4_K_M.gguf" in out
    assert "qwen3-vl-math-ocr-mmproj-f16.gguf" in out
    assert "ADAPTER_REPO_ID=linzialessandro/qwen3-vl-math-ocr" in out
    assert "space" in out
    assert secret_token not in out


def test_public_gate_refuses_when_pix2tex_not_beaten_on_every_test_set(tmp_path):
    losing_metrics = json.loads(json.dumps(WINNING_METRICS))
    losing_metrics["im2latex"]["exact_match"] = 0.49  # tie with pix2tex -> must refuse

    with pytest.raises(publish_hf.PublicGateError, match="im2latex"):
        publish_hf.check_public_gate(losing_metrics, BASELINES)

    losing_metrics["im2latex"]["exact_match"] = 0.42  # strictly worse -> must refuse
    adapter_dir, gguf_dir, metrics_path, baselines_path = _make_release_fixture(
        tmp_path, metrics=losing_metrics
    )
    with pytest.raises(SystemExit, match="Refusing --public"):
        publish_hf.main([
            "--user", "linzialessandro",
            "--name", "qwen3-vl-math-ocr",
            "--adapter-dir", str(adapter_dir),
            "--gguf-dir", str(gguf_dir),
            "--metrics", str(metrics_path),
            "--baselines", str(baselines_path),
            "--public",
        ])

    # Private dry-run is still allowed even if pix2tex is not beaten
    rc = publish_hf.main([
        "--user", "linzialessandro",
        "--name", "qwen3-vl-math-ocr",
        "--adapter-dir", str(adapter_dir),
        "--gguf-dir", str(gguf_dir),
        "--metrics", str(metrics_path),
        "--baselines", str(baselines_path),
    ])
    assert rc == 0


def test_execute_calls_hf_api_private_by_default_and_never_leaks_token(tmp_path, capsys, monkeypatch):
    adapter_dir, gguf_dir, metrics_path, baselines_path = _make_release_fixture(tmp_path)
    secret_token = "hf_VERY_SECRET_EXECUTE_TOKEN_98765"
    monkeypatch.setenv("HF_TOKEN", secret_token)

    calls = []
    init_tokens = []

    class FakeHfApi:
        def __init__(self, token=None):
            init_tokens.append(token)

        def create_repo(self, **kwargs):
            calls.append(("create_repo", kwargs))

        def upload_folder(self, **kwargs):
            calls.append(("upload_folder", kwargs))

        def upload_file(self, **kwargs):
            calls.append(("upload_file", kwargs))

        def add_space_variable(self, **kwargs):
            calls.append(("add_space_variable", kwargs))

    fake_hub = types.SimpleNamespace(HfApi=FakeHfApi)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    rc = publish_hf.main([
        "--user", "linzialessandro",
        "--name", "qwen3-vl-math-ocr",
        "--adapter-dir", str(adapter_dir),
        "--gguf-dir", str(gguf_dir),
        "--metrics", str(metrics_path),
        "--baselines", str(baselines_path),
        "--execute",
    ])
    assert rc == 0
    assert init_tokens == [secret_token]

    captured = capsys.readouterr()
    combined = captured.out + captured.err
    assert secret_token not in combined

    created = [kw for name, kw in calls if name == "create_repo"]
    assert len(created) == 3
    assert all(c["private"] is True for c in created)
    assert {(c["repo_id"], c["repo_type"]) for c in created} == {
        ("linzialessandro/qwen3-vl-math-ocr", "model"),
        ("linzialessandro/qwen3-vl-math-ocr-GGUF", "model"),
        ("linzialessandro/qwen3-vl-math-ocr", "space"),
    }
    space_create = [c for c in created if c["repo_type"] == "space"][0]
    assert space_create["space_sdk"] == "gradio"

    space_vars = [kw for name, kw in calls if name == "add_space_variable"]
    assert space_vars == [
        {
            "repo_id": "linzialessandro/qwen3-vl-math-ocr",
            "key": "ADAPTER_REPO_ID",
            "value": "linzialessandro/qwen3-vl-math-ocr",
        }
    ]

    gguf_uploads = [
        kw["path_in_repo"]
        for name, kw in calls
        if name == "upload_file" and kw["repo_id"] == "linzialessandro/qwen3-vl-math-ocr-GGUF"
    ]
    assert "qwen3-vl-math-ocr-Q4_K_M.gguf" in gguf_uploads
    assert "qwen3-vl-math-ocr-Q8_0.gguf" in gguf_uploads
    assert "qwen3-vl-math-ocr-mmproj-f16.gguf" in gguf_uploads
    assert "README.md" in gguf_uploads


def test_execute_public_sets_private_false_when_gate_passes(tmp_path, monkeypatch):
    adapter_dir, gguf_dir, metrics_path, baselines_path = _make_release_fixture(tmp_path)
    monkeypatch.setenv("HF_TOKEN", "hf_PUBLIC_TEST_TOKEN_000")

    created = []

    class FakeHfApi:
        def __init__(self, token=None):
            pass

        def create_repo(self, **kwargs):
            created.append(kwargs)

        def upload_folder(self, **kwargs):
            pass

        def upload_file(self, **kwargs):
            pass

        def add_space_variable(self, **kwargs):
            pass

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(HfApi=FakeHfApi))

    rc = publish_hf.main([
        "--user", "linzialessandro",
        "--name", "qwen3-vl-math-ocr",
        "--adapter-dir", str(adapter_dir),
        "--gguf-dir", str(gguf_dir),
        "--metrics", str(metrics_path),
        "--baselines", str(baselines_path),
        "--public",
        "--execute",
    ])
    assert rc == 0
    assert len(created) == 3
    assert all(c["private"] is False for c in created)


def test_execute_requires_hf_token_and_scrubs_token_on_error(tmp_path, monkeypatch):
    adapter_dir, gguf_dir, metrics_path, baselines_path = _make_release_fixture(tmp_path)
    monkeypatch.delenv("HF_TOKEN", raising=False)

    with pytest.raises(SystemExit, match="HF_TOKEN"):
        publish_hf.main([
            "--user", "linzialessandro",
            "--name", "qwen3-vl-math-ocr",
            "--adapter-dir", str(adapter_dir),
            "--gguf-dir", str(gguf_dir),
            "--metrics", str(metrics_path),
            "--baselines", str(baselines_path),
            "--execute",
        ])

    secret_token = "hf_LEAK_CHECK_TOKEN_XYZ"
    monkeypatch.setenv("HF_TOKEN", secret_token)

    class FailingHfApi:
        def __init__(self, token=None):
            self._tok = token

        def create_repo(self, **kwargs):
            raise RuntimeError(f"auth error with token {self._tok}")

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(HfApi=FailingHfApi))

    with pytest.raises(RuntimeError) as exc_info:
        publish_hf.main([
            "--user", "linzialessandro",
            "--name", "qwen3-vl-math-ocr",
            "--adapter-dir", str(adapter_dir),
            "--gguf-dir", str(gguf_dir),
            "--metrics", str(metrics_path),
            "--baselines", str(baselines_path),
            "--execute",
        ])
    assert secret_token not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)


def test_subprocess_dry_run_never_outputs_hf_token(tmp_path):
    adapter_dir, gguf_dir, metrics_path, baselines_path = _make_release_fixture(tmp_path)
    secret_token = "hf_SUBPROCESS_SECRET_TOKEN_4242"
    env = dict(os.environ)
    env["HF_TOKEN"] = secret_token
    script = os.path.join(ROOT, "scripts", "publish_hf.py")
    proc = subprocess.run(
        [
            sys.executable,
            script,
            "--user", "linzialessandro",
            "--name", "qwen3-vl-math-ocr",
            "--adapter-dir", str(adapter_dir),
            "--gguf-dir", str(gguf_dir),
            "--metrics", str(metrics_path),
            "--baselines", str(baselines_path),
        ],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert secret_token not in proc.stdout
    assert secret_token not in proc.stderr


def test_execute_missing_mmproj_fails_loudly(tmp_path, monkeypatch):
    adapter_dir, gguf_dir, metrics_path, baselines_path = _make_release_fixture(tmp_path)
    (gguf_dir / "qwen3-vl-math-ocr-mmproj-f16.gguf").unlink()
    monkeypatch.setenv("HF_TOKEN", "hf_DUMMY_TOKEN")

    with pytest.raises(FileNotFoundError, match="mmproj"):
        publish_hf.main([
            "--user", "linzialessandro",
            "--name", "qwen3-vl-math-ocr",
            "--adapter-dir", str(adapter_dir),
            "--gguf-dir", str(gguf_dir),
            "--metrics", str(metrics_path),
            "--baselines", str(baselines_path),
            "--execute",
        ])



def test_skip_space_plans_no_space_actions(tmp_path, capsys):
    adapter_dir, gguf_dir, metrics_path, baselines_path = _make_release_fixture(tmp_path)
    rc = publish_hf.main([
        "--user", "linzialessandro",
        "--name", "qwen3-vl-math-ocr",
        "--adapter-dir", str(adapter_dir),
        "--gguf-dir", str(gguf_dir),
        "--metrics", str(metrics_path),
        "--baselines", str(baselines_path),
        "--skip-space",
    ])
    assert rc == 0
    out = capsys.readouterr().out
    assert "qwen3-vl-math-ocr-GGUF" in out
    assert "type=space" not in out and "space repo" not in out
    assert "ADAPTER_REPO_ID" not in out


def test_adapter_upload_excludes_pickles_and_old_readme(tmp_path, monkeypatch):
    import fnmatch

    adapter_dir, gguf_dir, metrics_path, baselines_path = _make_release_fixture(tmp_path)
    (adapter_dir / "training_args.bin").write_bytes(b"pickle")
    (adapter_dir / "weights.pt").write_bytes(b"pickle")
    (adapter_dir / "state.pth").write_bytes(b"pickle")
    (adapter_dir / "extra.pkl").write_bytes(b"pickle")
    (adapter_dir / "raw.pickle").write_bytes(b"pickle")
    (adapter_dir / "README.md").write_text("old auto-generated card", encoding="utf-8")
    (adapter_dir / "SHA256SUMS").write_text("deadbeef  training_args.bin\n", encoding="utf-8")
    (adapter_dir / "adapter_model.safetensors").write_bytes(b"safe")

    monkeypatch.setenv("HF_TOKEN", "hf_IGNORE_TEST_TOKEN")
    folder_calls = []

    class FakeHfApi:
        def __init__(self, token=None):
            pass

        def create_repo(self, **kwargs):
            pass

        def upload_folder(self, **kwargs):
            folder_calls.append(kwargs)

        def upload_file(self, **kwargs):
            pass

        def add_space_variable(self, **kwargs):
            pass

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(HfApi=FakeHfApi))

    rc = publish_hf.main([
        "--user", "linzialessandro",
        "--name", "qwen3-vl-math-ocr",
        "--adapter-dir", str(adapter_dir),
        "--gguf-dir", str(gguf_dir),
        "--metrics", str(metrics_path),
        "--baselines", str(baselines_path),
        "--skip-space",
        "--execute",
    ])
    assert rc == 0
    assert len(folder_calls) == 1
    patterns = folder_calls[0]["ignore_patterns"]
    for blocked in ("training_args.bin", "weights.pt", "state.pth", "extra.pkl", "raw.pickle", "README.md", "SHA256SUMS"):
        assert any(fnmatch.fnmatch(blocked, pat) for pat in patterns), f"{blocked} not excluded by {patterns}"
    for allowed in ("adapter_config.json", "adapter_model.safetensors", "tokenizer.json"):
        assert not any(fnmatch.fnmatch(allowed, pat) for pat in patterns), f"{allowed} unexpectedly excluded"

