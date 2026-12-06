"""Offline unit tests for scripts/publish_hf.py (no GPU, no network, mocked HF Hub)."""
import fnmatch
import io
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


EXPECTED_ADAPTER_FILES = [
    "adapter_config.json",
    "adapter_model.safetensors",
    "chat_template.jinja",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
]


def _make_release_fixture(tmp_path, metrics=None):
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
    (adapter_dir / "adapter_model.safetensors").write_bytes(b"safe-weights")
    (adapter_dir / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")
    (adapter_dir / "processor_config.json").write_text("{}", encoding="utf-8")
    (adapter_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    (adapter_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")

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


def _make_fake_hf_api(*, extra_remote_files=None, hardware_error=None):
    """Build a FakeHfApi class and shared state for offline publish tests."""
    state = {
        "init_tokens": [],
        "calls": [],
        "repo_files": {},
        "uploaded_texts": {},
    }
    extra_remote_files = extra_remote_files or {}

    class FakeHfApi:
        def __init__(self, token=None):
            state["init_tokens"].append(token)

        def create_repo(self, **kwargs):
            state["calls"].append(("create_repo", kwargs))
            key = (kwargs["repo_id"], kwargs["repo_type"])
            state["repo_files"].setdefault(key, set())

        def upload_folder(self, **kwargs):
            state["calls"].append(("upload_folder", kwargs))
            key = (kwargs["repo_id"], kwargs["repo_type"])
            bucket = state["repo_files"].setdefault(key, set())
            allow = kwargs.get("allow_patterns")
            ignore = kwargs.get("ignore_patterns")
            root = kwargs["folder_path"]
            for dirpath, _dirnames, filenames in os.walk(root):
                for fname in sorted(filenames):
                    full = os.path.join(dirpath, fname)
                    rel = os.path.relpath(full, root).replace(os.sep, "/")
                    if allow is not None and not any(fnmatch.fnmatch(rel, p) for p in allow):
                        continue
                    if ignore is not None and any(
                        fnmatch.fnmatch(rel, p) or fnmatch.fnmatch(fname, p) for p in ignore
                    ):
                        continue
                    bucket.add(rel)

        def upload_file(self, **kwargs):
            state["calls"].append(("upload_file", kwargs))
            key = (kwargs["repo_id"], kwargs["repo_type"])
            state["repo_files"].setdefault(key, set()).add(kwargs["path_in_repo"])
            payload = kwargs.get("path_or_fileobj")
            if isinstance(payload, io.BytesIO):
                state["uploaded_texts"][(kwargs["repo_id"], kwargs["path_in_repo"])] = (
                    payload.getvalue().decode("utf-8")
                )

        def list_repo_files(self, **kwargs):
            state["calls"].append(("list_repo_files", kwargs))
            key = (kwargs["repo_id"], kwargs["repo_type"])
            files = set(state["repo_files"].get(key, set()))
            files |= set(extra_remote_files.get(kwargs["repo_id"], ()))
            return sorted(files)

        def update_repo_settings(self, **kwargs):
            state["calls"].append(("update_repo_settings", kwargs))

        def add_space_variable(self, **kwargs):
            state["calls"].append(("add_space_variable", kwargs))

        def request_space_hardware(self, **kwargs):
            state["calls"].append(("request_space_hardware", kwargs))
            if hardware_error is not None:
                raise hardware_error

    return FakeHfApi, state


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
    assert "allow_patterns" in out
    assert "verify_repo_files" in out
    assert "update_repo_settings" not in out
    assert secret_token not in out


def test_dry_run_public_prints_private_first_verify_then_flip(tmp_path, capsys):
    adapter_dir, gguf_dir, metrics_path, baselines_path = _make_release_fixture(tmp_path)
    rc = publish_hf.main([
        "--user", "linzialessandro",
        "--name", "qwen3-vl-math-ocr",
        "--adapter-dir", str(adapter_dir),
        "--gguf-dir", str(gguf_dir),
        "--metrics", str(metrics_path),
        "--baselines", str(baselines_path),
        "--public",
        "--skip-space",
    ])
    assert rc == 0
    out = capsys.readouterr().out
    assert "allow_patterns" in out
    assert "verify_repo_files" in out
    assert "update_repo_settings" in out
    assert "create_repo linzialessandro/qwen3-vl-math-ocr (type=model, visibility=private)" in out
    assert "create_repo linzialessandro/qwen3-vl-math-ocr-GGUF (type=model, visibility=private)" in out
    assert "update_repo_settings linzialessandro/qwen3-vl-math-ocr (type=model, visibility=public)" in out
    assert "update_repo_settings linzialessandro/qwen3-vl-math-ocr-GGUF (type=model, visibility=public)" in out
    assert out.index("verify_repo_files") < out.index("update_repo_settings")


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

    FakeHfApi, state = _make_fake_hf_api(
        extra_remote_files={"linzialessandro/qwen3-vl-math-ocr": [".gitattributes"]}
    )
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(HfApi=FakeHfApi))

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
    assert state["init_tokens"] == [secret_token]

    captured = capsys.readouterr()
    combined = captured.out + captured.err
    assert secret_token not in combined

    calls = state["calls"]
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

    # Default run stays private: no update_repo_settings calls
    assert [kw for name, kw in calls if name == "update_repo_settings"] == []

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

    # Uploaded adapter model card uses the final metrics path and mentions Unsloth
    adapter_card = state["uploaded_texts"][("linzialessandro/qwen3-vl-math-ocr", "README.md")]
    assert "results/finetuned_final/metrics.json" in adapter_card
    assert "Unsloth" in adapter_card


def test_execute_public_creates_private_verifies_then_flips_visibility(tmp_path, monkeypatch):
    adapter_dir, gguf_dir, metrics_path, baselines_path = _make_release_fixture(tmp_path)
    monkeypatch.setenv("HF_TOKEN", "hf_PUBLIC_TEST_TOKEN_000")

    FakeHfApi, state = _make_fake_hf_api(
        extra_remote_files={
            "linzialessandro/qwen3-vl-math-ocr": [".gitattributes"],
            "linzialessandro/qwen3-vl-math-ocr-GGUF": [".gitattributes"],
        }
    )
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(HfApi=FakeHfApi))

    rc = publish_hf.main([
        "--user", "linzialessandro",
        "--name", "qwen3-vl-math-ocr",
        "--adapter-dir", str(adapter_dir),
        "--gguf-dir", str(gguf_dir),
        "--metrics", str(metrics_path),
        "--baselines", str(baselines_path),
        "--public",
        "--skip-space",
        "--execute",
    ])
    assert rc == 0

    calls = state["calls"]
    created = [kw for name, kw in calls if name == "create_repo"]
    assert len(created) == 2
    assert all(c["private"] is True for c in created)
    assert all(c["exist_ok"] is True for c in created)

    verified = [kw for name, kw in calls if name == "list_repo_files"]
    assert [(v["repo_id"], v["repo_type"]) for v in verified] == [
        ("linzialessandro/qwen3-vl-math-ocr", "model"),
        ("linzialessandro/qwen3-vl-math-ocr-GGUF", "model"),
    ]

    flipped = [kw for name, kw in calls if name == "update_repo_settings"]
    assert flipped == [
        {
            "repo_id": "linzialessandro/qwen3-vl-math-ocr",
            "private": False,
            "repo_type": "model",
        },
        {
            "repo_id": "linzialessandro/qwen3-vl-math-ocr-GGUF",
            "private": False,
            "repo_type": "model",
        },
    ]

    # All verify calls happen before any visibility flip
    call_names = [name for name, _ in calls]
    last_verify = max(i for i, n in enumerate(call_names) if n == "list_repo_files")
    first_flip = min(i for i, n in enumerate(call_names) if n == "update_repo_settings")
    assert last_verify < first_flip


def test_execute_public_unexpected_remote_file_raises_and_does_not_flip(tmp_path, monkeypatch):
    adapter_dir, gguf_dir, metrics_path, baselines_path = _make_release_fixture(tmp_path)
    monkeypatch.setenv("HF_TOKEN", "hf_VERIFY_FAIL_TOKEN")

    for bad_repo, bad_file in (
        ("linzialessandro/qwen3-vl-math-ocr", "training_args.bin"),
        ("linzialessandro/qwen3-vl-math-ocr-GGUF", "SHA256SUMS"),
    ):
        FakeHfApi, state = _make_fake_hf_api(extra_remote_files={bad_repo: [bad_file]})
        monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(HfApi=FakeHfApi))

        with pytest.raises(RuntimeError, match=bad_file):
            publish_hf.main([
                "--user", "linzialessandro",
                "--name", "qwen3-vl-math-ocr",
                "--adapter-dir", str(adapter_dir),
                "--gguf-dir", str(gguf_dir),
                "--metrics", str(metrics_path),
                "--baselines", str(baselines_path),
                "--public",
                "--skip-space",
                "--execute",
            ])

        flipped = [kw for name, kw in state["calls"] if name == "update_repo_settings"]
        assert flipped == [], f"Visibility must not be flipped when {bad_repo} has {bad_file}"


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


def test_adapter_upload_uses_strict_allow_patterns(tmp_path, monkeypatch):
    adapter_dir, gguf_dir, metrics_path, baselines_path = _make_release_fixture(tmp_path)
    (adapter_dir / "training_args.bin").write_bytes(b"pickle")
    (adapter_dir / "weights.pt").write_bytes(b"pickle")
    (adapter_dir / "state.pth").write_bytes(b"pickle")
    (adapter_dir / "extra.pkl").write_bytes(b"pickle")
    (adapter_dir / "raw.pickle").write_bytes(b"pickle")
    (adapter_dir / "README.md").write_text("old auto-generated card", encoding="utf-8")
    (adapter_dir / "SHA256SUMS").write_text("deadbeef  training_args.bin\n", encoding="utf-8")

    monkeypatch.setenv("HF_TOKEN", "hf_ALLOW_TEST_TOKEN")
    FakeHfApi, state = _make_fake_hf_api()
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
    folder_calls = [kw for name, kw in state["calls"] if name == "upload_folder"]
    assert len(folder_calls) == 1
    patterns = folder_calls[0]["allow_patterns"]
    assert patterns == EXPECTED_ADAPTER_FILES
    for allowed in EXPECTED_ADAPTER_FILES:
        assert any(fnmatch.fnmatch(allowed, pat) for pat in patterns), f"{allowed} not allowed by {patterns}"
    for blocked in ("training_args.bin", "weights.pt", "state.pth", "extra.pkl", "raw.pickle", "README.md", "SHA256SUMS"):
        assert not any(fnmatch.fnmatch(blocked, pat) for pat in patterns), f"{blocked} unexpectedly allowed"

    # Only the six adapter files + separately uploaded README.md end up in the repo
    uploaded_adapter_files = state["repo_files"][("linzialessandro/qwen3-vl-math-ocr", "model")]
    assert uploaded_adapter_files == set(EXPECTED_ADAPTER_FILES) | {"README.md"}


def test_build_gguf_readme_includes_license_base_model_caveats_and_llamacpp_flags():
    readme = publish_hf.build_gguf_readme(
        "linzialessandro/qwen3-vl-math-ocr",
        "linzialessandro/qwen3-vl-math-ocr-GGUF",
        [
            "/tmp/qwen3-vl-math-ocr-Q4_K_M.gguf",
            "/tmp/qwen3-vl-math-ocr-Q8_0.gguf",
            "/tmp/qwen3-vl-math-ocr-mmproj-f16.gguf",
        ],
    )
    frontmatter, body = readme.split("\n---\n", 1)
    assert "license: cc-by-nc-sa-4.0" in frontmatter
    assert "base_model: Qwen/Qwen3-VL-2B-Instruct" in frontmatter
    assert "linzialessandro/math-ocr-data" in frontmatter

    assert "Qwen/Qwen3-VL-2B-Instruct" in body
    assert "https://huggingface.co/linzialessandro/qwen3-vl-math-ocr" in body
    assert "## License" in body
    assert "CC BY-NC-SA 4.0" in body

    # Caveats
    low = body.lower()
    assert "not a general document ocr" in low
    assert "homework" in low and "solver" in low
    assert "phone photos" in low
    assert "compile-rate" in low or "compile rate" in low

    # llama.cpp flags & prompt
    assert "-c 4096 --image-max-tokens 1024" in body
    assert "--temp 0" in body
    assert "Transcribe the mathematical formula in this image into LaTeX." in body


def test_space_only_dry_run_plans_only_space_and_zerogpu(capsys, monkeypatch):
    secret_token = "hf_SPACE_ONLY_DRY_RUN_SECRET_777"
    monkeypatch.setenv("HF_TOKEN", secret_token)

    rc = publish_hf.main([
        "--user", "linzialessandro",
        "--name", "qwen3-vl-math-ocr",
        "--space-only",
        "--public",
    ])
    assert rc == 0
    captured = capsys.readouterr()
    out = captured.out + captured.err

    assert "space repo" in out
    assert "cpu-basic" in out
    assert "create_repo linzialessandro/qwen3-vl-math-ocr (type=space, visibility=private, sdk=gradio, hardware=cpu-basic)" in out
    assert "verify_repo_files linzialessandro/qwen3-vl-math-ocr (type=space" in out
    assert "add_space_variable linzialessandro/qwen3-vl-math-ocr ADAPTER_REPO_ID=linzialessandro/qwen3-vl-math-ocr" in out
    assert "request_space_hardware linzialessandro/qwen3-vl-math-ocr (hardware=cpu-basic)" in out
    assert "update_repo_settings linzialessandro/qwen3-vl-math-ocr (type=space, visibility=public)" in out

    # Must not plan adapter or GGUF repos/uploads
    assert "adapter repo" not in out
    assert "gguf repo" not in out
    assert "qwen3-vl-math-ocr-GGUF" not in out
    assert "type=model" not in out
    assert "upload_file" not in out
    assert secret_token not in out


def test_space_only_public_execute_end_to_end(capsys, monkeypatch):
    secret_token = "hf_SPACE_ONLY_EXEC_SECRET_888"
    monkeypatch.setenv("HF_TOKEN", secret_token)

    FakeHfApi, state = _make_fake_hf_api(
        extra_remote_files={"linzialessandro/qwen3-vl-math-ocr": [".gitattributes"]}
    )
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(HfApi=FakeHfApi))

    rc = publish_hf.main([
        "--user", "linzialessandro",
        "--name", "qwen3-vl-math-ocr",
        "--space-only",
        "--public",
        "--execute",
    ])
    assert rc == 0
    assert state["init_tokens"] == [secret_token]

    captured = capsys.readouterr()
    assert secret_token not in (captured.out + captured.err)

    calls = state["calls"]
    call_names = [name for name, _ in calls]
    assert call_names == [
        "create_repo",
        "upload_folder",
        "list_repo_files",
        "add_space_variable",
        "request_space_hardware",
        "update_repo_settings",
    ]

    # Only the Space repo is created, private first, with cpu-basic
    _, create_kw = calls[0]
    assert create_kw == {
        "repo_id": "linzialessandro/qwen3-vl-math-ocr",
        "repo_type": "space",
        "private": True,
        "exist_ok": True,
        "space_sdk": "gradio",
        "space_hardware": "cpu-basic",
    }

    # Only space/ is uploaded, with explicit allow list and __pycache__ ignored
    _, upload_kw = calls[1]
    assert upload_kw["repo_type"] == "space"
    assert upload_kw["allow_patterns"] == publish_hf.SPACE_EXPECTED_FILES
    assert "__pycache__" in upload_kw["ignore_patterns"]
    assert "*.pyc" in upload_kw["ignore_patterns"]
    uploaded_space = state["repo_files"][("linzialessandro/qwen3-vl-math-ocr", "space")]
    assert uploaded_space == set(publish_hf.SPACE_EXPECTED_FILES)

    # Public variable ADAPTER_REPO_ID set (no secrets)
    _, var_kw = calls[3]
    assert var_kw == {
        "repo_id": "linzialessandro/qwen3-vl-math-ocr",
        "key": "ADAPTER_REPO_ID",
        "value": "linzialessandro/qwen3-vl-math-ocr",
    }

    # Hardware requested is cpu-basic only
    _, hw_kw = calls[4]
    assert hw_kw == {
        "repo_id": "linzialessandro/qwen3-vl-math-ocr",
        "hardware": "cpu-basic",
    }

    # Flipped public only at the end
    _, pub_kw = calls[5]
    assert pub_kw == {
        "repo_id": "linzialessandro/qwen3-vl-math-ocr",
        "private": False,
        "repo_type": "space",
    }

    # No model/GGUF repos touched
    assert all(kw.get("repo_type") != "model" for _, kw in calls)
    assert all("GGUF" not in str(kw.get("repo_id", "")) for _, kw in calls)


def test_space_only_payment_error_aborts_without_fallback_or_public_flip(monkeypatch):
    secret_token = "hf_SPACE_BILLING_SECRET_999"
    monkeypatch.setenv("HF_TOKEN", secret_token)

    FakeHfApi, state = _make_fake_hf_api(
        hardware_error=RuntimeError(
            f"402 Payment Required: please add a payment method to upgrade (token={secret_token})"
        )
    )
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(HfApi=FakeHfApi))

    with pytest.raises(RuntimeError, match="billing/payment") as exc_info:
        publish_hf.main([
            "--user", "linzialessandro",
            "--name", "qwen3-vl-math-ocr",
            "--space-only",
            "--public",
            "--execute",
        ])

    assert secret_token not in str(exc_info.value)
    hw_calls = [kw for name, kw in state["calls"] if name == "request_space_hardware"]
    assert hw_calls == [
        {"repo_id": "linzialessandro/qwen3-vl-math-ocr", "hardware": "cpu-basic"}
    ]
    assert [kw for name, kw in state["calls"] if name == "update_repo_settings"] == []


def test_space_only_accepts_zerogpu_hardware_when_requested(capsys):
    rc = publish_hf.main([
        "--user", "linzialessandro",
        "--name", "qwen3-vl-math-ocr",
        "--space-only",
        "--hardware", "zero-a10g",
    ])
    assert rc == 0
    out = capsys.readouterr().out
    assert "hardware=zero-a10g" in out
    assert "t4-small" not in out


def test_space_only_incompatible_with_skip_space_and_rejects_paid_hardware():
    with pytest.raises(SystemExit):
        publish_hf.parse_args([
            "--user", "linzialessandro",
            "--name", "qwen3-vl-math-ocr",
            "--space-only",
            "--skip-space",
        ])

    for paid in ("t4-small", "a10g-small", "a100-large", "l4x1", "cpu-upgrade"):
        with pytest.raises(ValueError, match="non-free Space hardware"):
            publish_hf.build_plan(
                user="linzialessandro",
                name="qwen3-vl-math-ocr",
                space_only=True,
                space_hardware=paid,
            )

