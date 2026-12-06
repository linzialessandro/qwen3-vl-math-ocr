"""Offline unit tests for space/ Gradio demo (no GPU, no network)."""
import importlib.util
import os

from PIL import Image

ROOT = os.path.join(os.path.dirname(__file__), "..")
SPACE_DIR = os.path.join(ROOT, "space")


def _load_space_app():
    spec = importlib.util.spec_from_file_location("space_app", os.path.join(SPACE_DIR, "app.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_space_readme_has_hf_yaml_and_license():
    text = open(os.path.join(SPACE_DIR, "README.md"), encoding="utf-8").read()
    assert text.startswith("---\n")
    frontmatter = text.split("---", 2)[1]
    assert "sdk: gradio" in frontmatter
    assert "suggested_hardware: cpu-basic" in frontmatter
    assert "app_file: app.py" in frontmatter
    assert "license: cc-by-nc-sa-4.0" in frontmatter
    assert "Qwen/Qwen3-VL-2B-Instruct" in text
    assert "https://huggingface.co/linzialessandro/qwen3-vl-math-ocr" in text
    assert "https://huggingface.co/datasets/linzialessandro/math-ocr-data" in text
    for ex_id in (
        "crohme2023-test-form_5_742_E3707",
        "im2latex-test-40919510bf",
        "mathwriting-test-605ce333860b7356",
    ):
        assert ex_id in text


def test_space_requirements_lists_core_deps():
    reqs = open(os.path.join(SPACE_DIR, "requirements.txt")).read().lower()
    for pkg in ("gradio", "torch", "transformers", "peft", "pillow"):
        assert pkg in reqs


def test_model_config_reads_env_vars(monkeypatch):
    app = _load_space_app()
    monkeypatch.delenv("BASE_MODEL_ID", raising=False)
    monkeypatch.delenv("ADAPTER_REPO_ID", raising=False)
    assert app.get_model_config() == ("Qwen/Qwen3-VL-2B-Instruct", None)

    monkeypatch.setenv("BASE_MODEL_ID", "org/custom-base")
    monkeypatch.setenv("ADAPTER_REPO_ID", "org/math-ocr-lora")
    assert app.get_model_config() == ("org/custom-base", "org/math-ocr-lora")


def test_extract_and_prepare_image_handles_upload_and_sketch():
    app = _load_space_app()
    assert app.extract_image(None) is None

    rgba = Image.new("RGBA", (32, 16), (0, 0, 0, 0))
    got = app.extract_image({"composite": rgba})
    assert isinstance(got, Image.Image)

    prepped = app.prepare_image(got)
    assert prepped.mode == "RGB"
    assert prepped.getpixel((0, 0)) == (255, 255, 255)
    assert min(prepped.size) >= app.MIN_SIDE
    assert max(prepped.size) <= 2 * app.MAX_SIDE


def test_clean_repair_preview_and_empty_transcribe():
    app = _load_space_app()
    raw = "```latex\n\\begin { m a t r i x } 1 & 0 \\\\ 0 & 1 \\end { m a t r i x }\n```"
    cleaned = app.repair_latex(app.clean_output(raw))
    assert cleaned == r"\begin{matrix} 1 & 0 \\ 0 & 1 \end{matrix}"
    assert app.format_preview(cleaned) == f"$$\n{cleaned}\n$$"

    latex, preview = app.transcribe(None)
    assert latex == ""
    assert "Upload or draw" in preview


def test_select_device_and_dtype_uses_fp32_on_cpu_and_bf16_only_when_supported():
    import types

    app = _load_space_app()

    cpu_torch = types.SimpleNamespace(
        float32="fp32",
        float16="fp16",
        bfloat16="bf16",
        cuda=types.SimpleNamespace(is_available=lambda: False),
    )
    assert app.select_device_and_dtype(cpu_torch) == ("cpu", "fp32")

    bf16_cuda = types.SimpleNamespace(
        float32="fp32",
        float16="fp16",
        bfloat16="bf16",
        cuda=types.SimpleNamespace(
            is_available=lambda: True,
            is_bf16_supported=lambda: True,
        ),
    )
    assert app.select_device_and_dtype(bf16_cuda) == ("cuda", "bf16")

    fp16_cuda = types.SimpleNamespace(
        float32="fp32",
        float16="fp16",
        bfloat16="bf16",
        cuda=types.SimpleNamespace(
            is_available=lambda: True,
            is_bf16_supported=lambda: False,
        ),
    )
    assert app.select_device_and_dtype(fp16_cuda) == ("cuda", "fp16")


def test_runtime_note_and_default_max_tokens(monkeypatch):
    import types

    app = _load_space_app()
    assert app.DEFAULT_MAX_NEW_TOKENS == 128

    cpu_torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False))
    monkeypatch.delenv("SPACES_ZERO_GPU", raising=False)
    cpu_note = app.get_runtime_note(cpu_torch)
    assert "cpu" in cpu_note.lower() and "slow" in cpu_note.lower()

    monkeypatch.setenv("SPACES_ZERO_GPU", "1")
    gpu_note = app.get_runtime_note(cpu_torch)
    assert "slow" not in gpu_note.lower()


def test_examples_resolve_to_existing_pngs_and_attribution():
    app = _load_space_app()
    assert len(app.EXAMPLES) == 3
    for ex in app.EXAMPLES:
        assert os.path.isfile(ex["path"]), f"Missing example file: {ex['path']}"
        with Image.open(ex["path"]) as im:
            assert im.size[0] > 0 and im.size[1] > 0
        assert ex["split"] == "test"

    note = app.format_examples_attribution()
    assert "linzialessandro/math-ocr-data" in note
    for ex in app.EXAMPLES:
        assert ex["id"] in note
        assert ex["license"] in note
