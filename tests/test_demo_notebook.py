"""Offline validation tests for notebooks/demo.ipynb (no GPU, no network)."""
import os
import re

import nbformat

ROOT = os.path.join(os.path.dirname(__file__), "..")
NOTEBOOK_PATH = os.path.join(ROOT, "notebooks", "demo.ipynb")


def test_demo_notebook_is_valid_v4_and_meets_spec():
    nb = nbformat.read(NOTEBOOK_PATH, as_version=4)
    nbformat.validate(nb)
    assert nb.nbformat == 4

    markdown_text = "\n".join(c.source for c in nb.cells if c.cell_type == "markdown")
    code_text = "\n".join(c.source for c in nb.cells if c.cell_type == "code")
    full_text = f"{markdown_text}\n{code_text}"

    # Required title, models, licenses, runtime guidance, and interactive pieces
    assert "qwen3-vl-math-ocr" in markdown_text
    assert "Qwen/Qwen3-VL-4B-Instruct" in full_text
    assert "Qwen/Qwen3-VL-2B-Instruct" not in full_text
    assert "linzialessandro/qwen3-vl-math-ocr" in full_text
    assert "mathocr.postprocess" in full_text or "from mathocr.postprocess import repair" in full_text
    assert "repair(" in code_text
    assert "CC BY-NC-SA 4.0" in markdown_text
    assert "Apache-2.0" in markdown_text
    assert "T4" in markdown_text
    assert "files.upload" in code_text
    assert "share=True" in code_text
    assert "merge_and_unload" in code_text

    # Three attributed example filenames and IDs
    for fname in ("crohme2023.png", "im2latex.png", "mathwriting.png"):
        assert fname in full_text
    for ex_id in (
        "crohme2023-test-form_5_742_E3707",
        "im2latex-test-40919510bf",
        "mathwriting-test-605ce333860b7356",
    ):
        assert ex_id in full_text

    # No Space demo link, no tokens/secrets, no Drive mount, no local home paths
    assert "huggingface.co/spaces" not in full_text
    assert "drive.mount" not in full_text
    assert "google.colab.drive" not in full_text
    assert "/home/box" not in full_text
    assert "HF_TOKEN" not in full_text
    assert "HUGGING_FACE_HUB_TOKEN" not in full_text
    assert not re.search(r"\bhf_[A-Za-z0-9]{10,}\b", full_text)

    # No saved outputs on code cells
    for cell in nb.cells:
        if cell.cell_type == "code":
            assert cell.get("outputs", []) == []
            assert cell.get("execution_count") is None
