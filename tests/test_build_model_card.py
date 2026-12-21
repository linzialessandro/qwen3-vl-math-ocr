"""Offline unit tests for scripts/build_model_card.py (no GPU, no network)."""
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import build_model_card as bmc  # noqa: E402


COLAB_URL = (
    "https://colab.research.google.com/github/linzialessandro/qwen3-vl-math-ocr/blob/main/notebooks/demo.ipynb"
)
COLAB_BADGE = (
    f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({COLAB_URL})"
)
SPACE_URL = "https://huggingface.co/spaces/linzialessandro/qwen3-vl-math-ocr"


SAMPLE_METRICS = {
    "crohme2019": {
        "n": 500,
        "exact_match": 0.72,
        "render_match": 0.81,
        "cer": 0.064,
        "compile_rate": 0.994,
    },
    "crohme2023": {
        "n": 500,
        "exact_match": 0.68,
        "render_match": 0.77,
        "cer": 0.071,
        "compile_rate": 0.992,
    },
    "im2latex": {
        "n": 500,
        "exact_match": 0.76,
        "render_match": 0.85,
        "cer": 0.048,
        "compile_rate": 0.986,
    },
    "mathwriting": {
        "n": 500,
        "exact_match": 0.54,
        "render_match": 0.66,
        "cer": 0.112,
        "compile_rate": 0.988,
    },
}

SAMPLE_BASELINES = {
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


def test_render_model_card_yaml_and_tables():
    template_text = open(bmc.DEFAULT_TEMPLATE, encoding="utf-8").read()
    rendered = bmc.render_model_card(
        template_text,
        SAMPLE_METRICS,
        SAMPLE_BASELINES,
        repo_id="linzialessandro/qwen3-vl-math-ocr",
        gguf_repo_id="linzialessandro/qwen3-vl-math-ocr-GGUF",
    )

    assert rendered.startswith("---\n")
    frontmatter = rendered.split("\n---\n", 1)[0]
    assert "license: cc-by-nc-sa-4.0" in frontmatter
    assert "base_model: Qwen/Qwen3-VL-2B-Instruct" in frontmatter
    assert "linzialessandro/math-ocr-data" in frontmatter
    assert "pipeline_tag: image-text-to-text" in frontmatter
    for tag in ("qwen3-vl", "lora", "math-ocr", "latex", "handwriting", "ocr"):
        assert f"  - {tag}" in frontmatter
    assert "model-index:" in frontmatter
    assert "name: linzialessandro/qwen3-vl-math-ocr" in frontmatter

    # Fine-tuned metrics and baseline comparison appear in body
    assert "| MathWriting | 500 | 54.0% | 66.0% | 0.112 | 98.8% |" in rendered
    assert "| IM2LATEX-100K | 500 | 76.0% | 85.0% | 0.048 | 98.6% |" in rendered
    assert "Qwen3-VL-2B-Instruct (zero-shot)" in rendered
    assert "pix2tex (zero-shot)" in rendered
    assert "49.0%" in rendered
    assert "linzialessandro/qwen3-vl-math-ocr-GGUF" in rendered
    assert COLAB_BADGE in rendered
    assert COLAB_URL in rendered
    assert SPACE_URL not in rendered
    assert "Demo Space" not in rendered
    assert "results/finetuned_final/metrics.json" in rendered
    assert "Unsloth" in rendered
    assert bmc.find_unfilled_placeholders(rendered) == []


def test_raw_template_fails_placeholder_check():
    raw_template = open(bmc.DEFAULT_TEMPLATE, encoding="utf-8").read()
    findings = bmc.find_unfilled_placeholders(raw_template)
    assert len(findings) >= 3
    assert "base_model: Qwen/Qwen3-VL-4B-Instruct" in raw_template
    assert "license: cc-by-nc-sa-4.0" in raw_template
    assert "Qwen3-VL-4B-Instruct" in raw_template
    assert "Apache-2.0" in raw_template
    assert "CC BY-NC-SA 4.0" in raw_template
    assert "CC BY-NC-SA 3.0" in raw_template
    assert "IM2LATEX-100K" in raw_template
    assert "63.46" in raw_template
    assert "79.98" in raw_template
    assert "72.17" in raw_template
    assert "79.65" in raw_template
    assert "results/v2_step4000_metrics.json" in raw_template
    assert "Qwen3-VL-2B-Instruct" not in raw_template


@pytest.mark.parametrize(
    "injected",
    [
        "Notes: {{unfilled_token}}",
        "See <repo> for details.",
        "Pending: TODO add benchmarks.",
        "*Fill in: extra details.*",
    ],
)
def test_render_fails_loudly_when_placeholder_remains(injected):
    template_text = open(bmc.DEFAULT_TEMPLATE, encoding="utf-8").read()
    # The renderer consumes the first remaining "*Fill in:*" span, if any.
    if "*Fill in:" not in template_text:
        template_text = template_text.replace(
            "- **Adaptation:**",
            "- **Adaptation:** *Fill in: unused renderer hook.*",
            1,
        )
    bad_template = template_text + f"\n\n## Extra\n\n{injected}\n"
    with pytest.raises(bmc.PlaceholderError, match="unfilled template placeholders"):
        bmc.render_model_card(
            bad_template,
            SAMPLE_METRICS,
            SAMPLE_BASELINES,
            repo_id="linzialessandro/qwen3-vl-math-ocr",
        )


def test_validation_rejects_missing_metrics_or_baselines():
    template_text = open(bmc.DEFAULT_TEMPLATE, encoding="utf-8").read()
    incomplete = {"im2latex": {"exact_match": 0.7, "cer": 0.05}}
    with pytest.raises(ValueError, match="render_match"):
        bmc.render_model_card(
            template_text,
            incomplete,
            SAMPLE_BASELINES,
            repo_id="linzialessandro/qwen3-vl-math-ocr",
        )

    missing_pix2tex = {"qwen3_vl_2b_zero_shot": SAMPLE_BASELINES["qwen3_vl_2b_zero_shot"]}
    with pytest.raises(ValueError, match="pix2tex"):
        bmc.render_model_card(
            template_text,
            SAMPLE_METRICS,
            missing_pix2tex,
            repo_id="linzialessandro/qwen3-vl-math-ocr",
        )


def test_cli_writes_rendered_readme(tmp_path):
    metrics_path = tmp_path / "metrics.json"
    baselines_path = tmp_path / "baselines.json"
    out_path = tmp_path / "README.md"
    metrics_path.write_text(json.dumps(SAMPLE_METRICS), encoding="utf-8")
    baselines_path.write_text(json.dumps(SAMPLE_BASELINES), encoding="utf-8")

    script = os.path.join(ROOT, "scripts", "build_model_card.py")
    subprocess.run(
        [
            sys.executable,
            script,
            "--metrics",
            str(metrics_path),
            "--baselines",
            str(baselines_path),
            "--repo-id",
            "linzialessandro/qwen3-vl-math-ocr",
            "--out",
            str(out_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    text = out_path.read_text(encoding="utf-8")
    assert "pipeline_tag: image-text-to-text" in text
    assert COLAB_BADGE in text
    assert COLAB_URL in text
    assert SPACE_URL not in text
    assert "results/finetuned_final/metrics.json" in text
    assert "Unsloth" in text
    assert bmc.find_unfilled_placeholders(text) == []


def test_readme_and_template_link_colab_badge_not_space():
    readme = open(os.path.join(ROOT, "README.md"), encoding="utf-8").read()
    template = open(bmc.DEFAULT_TEMPLATE, encoding="utf-8").read()
    assert COLAB_BADGE in readme
    assert COLAB_URL in readme
    assert SPACE_URL not in readme
    assert COLAB_BADGE in template
    assert COLAB_URL in template
    assert SPACE_URL not in template
    assert "Demo Space" not in template
    assert "results/v2_step4000_metrics.json" in readme
    assert "Qwen3-VL-4B-Instruct" in readme
    assert "98.28%" in readme
    assert "99.38%" in readme
