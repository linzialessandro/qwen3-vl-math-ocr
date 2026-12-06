#!/usr/bin/env python3
"""Render docs/model-card-template.md into a final Hugging Face README.md.

    python scripts/build_model_card.py \
        --metrics results/finetuned_final/metrics.json \
        --baselines results/baselines.json \
        --repo-id linzialessandro/qwen3-vl-math-ocr \
        --out dist/README.md

Reads a fine-tuned ``metrics.json`` (with ``exact_match``, ``render_match``,
``cer``, and ``compile_rate`` per test set) plus a baselines JSON containing
zero-shot Qwen3-VL-2B and pix2tex metrics, emits valid Hugging Face YAML
frontmatter, fills all template sections, and fails loudly if any template
placeholder remains.
"""
import argparse
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_TEMPLATE = os.path.join(ROOT, "docs", "model-card-template.md")
DEFAULT_BASE_MODEL = "Qwen/Qwen3-VL-2B-Instruct"
DEFAULT_DATASET = "linzialessandro/math-ocr-data"
DEFAULT_COLAB_URL = "https://colab.research.google.com/github/linzialessandro/qwen3-vl-math-ocr/blob/main/notebooks/demo.ipynb"
DEFAULT_SPACE_URL = DEFAULT_COLAB_URL
DEFAULT_LICENSE = "cc-by-nc-sa-4.0"
DEFAULT_PIPELINE_TAG = "image-text-to-text"
DEFAULT_METRICS_LINK = "results/finetuned_final/metrics.json"
DEFAULT_TAGS = ("qwen3-vl", "lora", "math-ocr", "latex", "handwriting", "ocr")
DEFAULT_ADAPTATION = (
    "LoRA on the language-model attention and MLP projections (r=16, alpha=16, no dropout; Unsloth/PEFT). "
    "4,000 steps at batch size 16 (8 x 2 accumulation), learning rate 2e-4 with cosine decay and 50 warmup steps, "
    "about one pass over a 63.7k-example mix, seed 3407. Trained across several Colab sessions that resumed from "
    "checkpoints: the first 1,236 steps in bf16 on an L4, the rest in fp16 on a T4."
)

REQUIRED_METRICS = ("exact_match", "render_match", "cer", "compile_rate")

SOURCE_LABELS = {
    "mathwriting": "MathWriting",
    "crohme2019": "CROHME 2019",
    "crohme2023": "CROHME 2023",
    "im2latex": "IM2LATEX-100K",
}

_ALLOWED_HTML_TAGS = {
    "a", "br", "code", "details", "div", "em", "h1", "h2", "h3", "h4",
    "hr", "img", "li", "ol", "p", "pre", "span", "strong", "sub", "summary",
    "sup", "table", "tbody", "td", "th", "thead", "tr", "ul",
}

_PLACEHOLDER_PATTERNS = (
    ("mustache", re.compile(r"\{\{[^{}]*\}\}")),
    ("fill_in", re.compile(r"\bfill\s+(?:in|after)\b", re.IGNORECASE)),
    ("comment_fill", re.compile(r"#\s*fill\b", re.IGNORECASE)),
    ("template_heading", re.compile(r"^#.*\btemplate\b", re.IGNORECASE | re.MULTILINE)),
    ("copy_instruction", re.compile(r"copy this file to the hugging face model repo", re.IGNORECASE)),
    ("citation_todo", re.compile(r"add this model's own citation once it is published", re.IGNORECASE)),
    ("todo_marker", re.compile(r"\b(?:TODO|TBD|FIXME|PLACEHOLDER)\b")),
    ("coming_cell", re.compile(r"\|\s*coming\s*\|", re.IGNORECASE)),
)
_ANGLE_PLACEHOLDER_RE = re.compile(r"<([A-Za-z][A-Za-z0-9_.-]*)>")


class PlaceholderError(ValueError):
    """Raised when one or more unfilled template placeholders remain."""


def _display_source(key):
    return SOURCE_LABELS.get(key, key)


def _fmt_pct(value):
    if value is None:
        return "—"
    return f"{100.0 * float(value):.1f}%"


def _fmt_cer(value):
    if value is None:
        return "—"
    return f"{float(value):.3f}"


def _split_frontmatter(template_text):
    """Return (frontmatter_str, body_str) from a markdown document."""
    if template_text.startswith("---\n"):
        parts = template_text.split("\n---\n", 1)
        if len(parts) == 2:
            return parts[0][4:], parts[1]
    return "", template_text


def _extract_tags_from_frontmatter(frontmatter_text):
    tags = []
    in_tags = False
    for line in frontmatter_text.splitlines():
        if re.match(r"^tags\s*:\s*$", line):
            in_tags = True
            continue
        if in_tags:
            m = re.match(r"^\s+-\s+(.+?)\s*$", line)
            if m:
                tags.append(m.group(1))
            elif line.strip() and not line.lstrip().startswith("#"):
                break
    return tags or list(DEFAULT_TAGS)


def validate_metrics(metrics):
    """Validate fine-tuned metrics dict: {source: {exact_match, render_match, cer, compile_rate}}."""
    if not isinstance(metrics, dict) or not metrics:
        raise ValueError("metrics.json must be a non-empty JSON object keyed by test set")
    for source, row in metrics.items():
        if not isinstance(row, dict):
            raise ValueError(f"metrics entry for {source!r} must be a JSON object")
        missing = [k for k in REQUIRED_METRICS if k not in row or row[k] is None]
        if missing:
            raise ValueError(
                f"metrics entry for {source!r} is missing required fields: {', '.join(missing)}"
            )


def normalize_baselines(baselines):
    """Validate and resolve zero-shot Qwen3-VL-2B and pix2tex entries from baselines JSON."""
    if not isinstance(baselines, dict) or not baselines:
        raise ValueError("baselines JSON must be a non-empty JSON object")

    qwen_key = None
    pix2tex_key = None
    for key in baselines:
        low = key.lower()
        if "pix2tex" in low:
            pix2tex_key = key
        elif "qwen" in low or "zero_shot" in low or "zero-shot" in low or "base" in low:
            qwen_key = key

    if qwen_key is None:
        raise ValueError("baselines JSON must include a zero-shot Qwen3-VL-2B entry")
    if pix2tex_key is None:
        raise ValueError("baselines JSON must include a pix2tex entry")

    for label, key in (("zero-shot Qwen3-VL-2B", qwen_key), ("pix2tex", pix2tex_key)):
        entry = baselines[key]
        if not isinstance(entry, dict) or not entry:
            raise ValueError(f"baseline {label!r} ({key!r}) must be a non-empty object keyed by test set")

    return {
        "qwen_zero_shot": baselines[qwen_key],
        "pix2tex": baselines[pix2tex_key],
    }


def build_yaml_frontmatter(
    *,
    repo_id,
    metrics,
    base_model=DEFAULT_BASE_MODEL,
    dataset=DEFAULT_DATASET,
    license_id=DEFAULT_LICENSE,
    pipeline_tag=DEFAULT_PIPELINE_TAG,
    tags=DEFAULT_TAGS,
):
    lines = [
        "---",
        "language:",
        "  - en",
        f"license: {license_id}",
        "library_name: transformers",
        f"pipeline_tag: {pipeline_tag}",
        f"base_model: {base_model}",
        "base_model_relation: adapter",
        "tags:",
    ]
    for tag in tags:
        lines.append(f"  - {tag}")
    lines.extend([
        "datasets:",
        f"  - {dataset}",
        "model-index:",
        f"  - name: {repo_id}",
        "    results:",
    ])
    for source in sorted(metrics):
        row = metrics[source]
        n = row.get("n")
        ds_label = f"math-ocr-data ({_display_source(source)} test"
        ds_label += f", n={n})" if n is not None else ")"
        lines.extend([
            "      - task:",
            f"          type: {pipeline_tag}",
            "          name: Handwritten and printed math to LaTeX",
            "        dataset:",
            f"          name: {ds_label}",
            f"          type: {dataset}",
            f"          config: {source}",
            "          split: test",
            "        metrics:",
            "          - type: exact_match",
            f"            value: {round(float(row['exact_match']) * 100.0, 2)}",
            "            name: Normalized exact match (%)",
            "          - type: render_match",
            f"            value: {round(float(row['render_match']) * 100.0, 2)}",
            "            name: Render match (%)",
            "          - type: cer",
            f"            value: {round(float(row['cer']), 4)}",
            "            name: Character error rate (CER)",
            "          - type: compile_rate",
            f"            value: {round(float(row['compile_rate']) * 100.0, 2)}",
            "            name: LaTeX compile rate (%)",
        ])
    lines.append("---")
    return "\n".join(lines)


def _render_evaluation_section(metrics, baselines, repo_id, metrics_link):
    sources = sorted(metrics)
    lines = [
        "## Evaluation",
        "",
        f"Held-out test results for `{repo_id}` (metrics JSON: `{metrics_link}`).",
        "",
        "### Fine-tuned model metrics",
        "",
        "| Test set | n | Exact match | Render match | CER | Compile rate |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for src in sources:
        row = metrics[src]
        n_str = str(row["n"]) if row.get("n") is not None else "—"
        lines.append(
            f"| {_display_source(src)} | {n_str} | {_fmt_pct(row['exact_match'])} "
            f"| {_fmt_pct(row['render_match'])} | {_fmt_cer(row['cer'])} "
            f"| {_fmt_pct(row['compile_rate'])} |"
        )

    lines.extend([
        "",
        "### Comparison against baselines (normalized exact match)",
        "",
        "| Model | " + " | ".join(_display_source(s) for s in sources) + " |",
        "|---|" + "---:|" * len(sources),
    ])

    def _row(label, source_map):
        cells = [
            _fmt_pct(source_map[s]["exact_match"]) if s in source_map and "exact_match" in source_map[s] else "—"
            for s in sources
        ]
        return f"| {label} | " + " | ".join(cells) + " |"

    lines.append(_row("Qwen3-VL-2B-Instruct (zero-shot)", baselines["qwen_zero_shot"]))
    lines.append(_row("pix2tex (zero-shot)", baselines["pix2tex"]))
    lines.append(_row(f"**{repo_id} (fine-tuned)**", metrics))
    lines.extend(_render_evaluation_notes(metrics, baselines))
    return "\n".join(lines)


def _n_range(source_map, sources):
    ns = sorted({source_map[s]["n"] for s in sources if s in source_map and source_map[s].get("n") is not None})
    return ", ".join(str(n) for n in ns) if ns else "unknown"


def _render_evaluation_notes(metrics, baselines):
    """How to read the tables: sample sizes and why the pix2tex rows look the way they do."""
    sources = sorted(metrics)
    ft_n = _n_range(metrics, sources)
    base_n = _n_range(baselines["qwen_zero_shot"], sources)
    p2t_n = _n_range(baselines["pix2tex"], sources)
    lines = [
        "",
        "### How to read these numbers",
        "",
        f"- The fine-tuned model was scored on the first n={ft_n} test images of each set. "
        f"The zero-shot Qwen3-VL-2B baseline used n={base_n} and pix2tex n={p2t_n}, "
        "so the baselines are the noisier numbers: with 100 images a percentage is good to about "
        "±10 points (95%), with 250 to about ±6.",
        "- *Exact match* is on normalized LaTeX (`mathocr/normalize.py`), so a correct answer in another house "
        "style counts as correct. *Render match* compares the rendered images of reference and prediction. "
        "*Compile rate* is the share of raw outputs that pdflatex accepts; part of the gap to 100% is output "
        "that spells an environment name letter by letter (`\\begin { m a t r i x }`), which "
        "`mathocr.postprocess.repair` fixes and which render match already applies.",
        "- pix2tex is trained on printed formulas only, so its 0% on the three handwritten sets is expected, "
        "not a sign that the comparison is broken. The fair head-to-head is IM2LATEX-100K (printed), where the "
        "fine-tuned model scores clearly higher than pix2tex.",
        "- All test images come from the held-out test splits of the public sources; training rows whose "
        "normalized formula appears in any test set were removed.",
    ]
    return lines


def _render_how_to_use_section(repo_id, base_model, gguf_repo_id, revision):
    gguf_prefix = repo_id.split("/")[-1]
    lines = [
        "## How to use",
        "",
        f"### Transformers + PEFT (revision `{revision}`)",
        "",
        "```python",
        "import torch",
        "from PIL import Image",
        "from peft import PeftModel",
        "from transformers import AutoModelForImageTextToText, AutoProcessor",
        "",
        f'BASE_MODEL = "{base_model}"',
        f'ADAPTER_REPO = "{repo_id}"',
        f'REVISION = "{revision}"',
        "",
        "processor = AutoProcessor.from_pretrained(BASE_MODEL)",
        "base = AutoModelForImageTextToText.from_pretrained(BASE_MODEL, dtype=torch.bfloat16)",
        "model = PeftModel.from_pretrained(base, ADAPTER_REPO, revision=REVISION).merge_and_unload()",
        "model.eval()",
        "",
        'image = Image.open("formula.png").convert("RGB")',
        'prompt = "Transcribe the mathematical formula in this image into LaTeX. Output only the LaTeX code, without $ signs or any explanation."',
        'messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]',
        "inputs = processor.apply_chat_template([messages], add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors='pt')",
        "with torch.inference_mode():",
        "    out = model.generate(**inputs, max_new_tokens=256, do_sample=False)",
        'print(processor.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))',
        "```",
    ]
    if gguf_repo_id:
        lines.extend([
            "",
            f"### llama.cpp / GGUF (`{gguf_repo_id}`)",
            "",
            "```bash",
            "llama-mtmd-cli \\",
            f"  -m {gguf_prefix}-Q4_K_M.gguf \\",
            f"  --mmproj {gguf_prefix}-mmproj-f16.gguf \\",
            "  --image formula.png \\",
            "  --temp 0 \\",
            '  -p "Transcribe the mathematical formula in this image into LaTeX. Output only the LaTeX code, without $ signs or any explanation."',
            "```",
        ])
    return "\n".join(lines)


def _render_citation_section(repo_id):
    slug = re.sub(r"[^a-z0-9]+", "", repo_id.split("/")[-1].lower()) or "mathocr"
    return "\n".join([
        "## Citation",
        "",
        "See the [dataset card](https://huggingface.co/datasets/linzialessandro/math-ocr-data)",
        "and [linzialessandro/qwen3-vl-math-ocr](https://github.com/linzialessandro/qwen3-vl-math-ocr)",
        "for BibTeX of the training sources. To cite this model:",
        "",
        "```bibtex",
        f"@misc{{linzi2026{slug},",
        f"  title        = {{{repo_id}}},",
        "  author       = {Linzi, Alessandro},",
        "  year         = {2026},",
        f"  howpublished = {{\\url{{https://huggingface.co/{repo_id}}}}}",
        "}",
        "```",
    ])


def _replace_section(body, heading, replacement):
    pattern = re.compile(
        rf"(^## {re.escape(heading)}\n.*?)(?=^## |\Z)",
        re.MULTILINE | re.DOTALL,
    )
    new_body, count = pattern.subn(lambda _m: replacement.rstrip() + "\n\n", body, count=1)
    if count != 1:
        raise ValueError(f"Template is missing required section: '## {heading}'")
    return new_body


def find_unfilled_placeholders(text):
    """Return a list of descriptions for any unfilled placeholders remaining in text."""
    findings = []
    for name, pattern in _PLACEHOLDER_PATTERNS:
        for match in pattern.finditer(text):
            line_no = text.count("\n", 0, match.start()) + 1
            findings.append(f"line {line_no} ({name}): {match.group(0)!r}")

    for match in _ANGLE_PLACEHOLDER_RE.finditer(text):
        tag = match.group(1).lower()
        if tag in _ALLOWED_HTML_TAGS:
            continue
        # Ignore URLs like <https://...>
        if tag.startswith("http"):
            continue
        line_no = text.count("\n", 0, match.start()) + 1
        findings.append(f"line {line_no} (angle_placeholder): {match.group(0)!r}")

    return findings


def render_model_card(
    template_text,
    metrics,
    baselines,
    *,
    repo_id,
    base_model=DEFAULT_BASE_MODEL,
    dataset=DEFAULT_DATASET,
    gguf_repo_id=None,
    space_url=DEFAULT_SPACE_URL,
    revision="main",
    adaptation=DEFAULT_ADAPTATION,
    metrics_link=DEFAULT_METRICS_LINK,
):
    """Render a template string into a complete HF model card README.md."""
    validate_metrics(metrics)
    norm_baselines = normalize_baselines(baselines)

    frontmatter_raw, body = _split_frontmatter(template_text)
    tags = _extract_tags_from_frontmatter(frontmatter_raw)

    yaml_block = build_yaml_frontmatter(
        repo_id=repo_id,
        metrics=metrics,
        base_model=base_model,
        dataset=dataset,
        license_id=DEFAULT_LICENSE,
        pipeline_tag=DEFAULT_PIPELINE_TAG,
        tags=tags,
    )

    # Replace template title & copy instructions
    colab_badge = (
        f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({space_url})"
    )
    space_part = f" Interactive demo notebook: {colab_badge}." if space_url else ""
    body = re.sub(
        r"^# Model card \(template\)\n+Copy this file to the Hugging Face model repo[^\n]*\n(?:[^\n]+\n)*",
        (
            f"# {repo_id}\n\n"
            "LoRA adapter for handwritten and printed mathematical formula OCR to LaTeX, "
            f"fine-tuned from [`{base_model}`](https://huggingface.co/{base_model}).{space_part} "
            "Code for the project: "
            "[linzialessandro/qwen3-vl-math-ocr](https://github.com/linzialessandro/qwen3-vl-math-ocr).\n"
        ),
        body,
        count=1,
        flags=re.MULTILINE,
    )

    # Replace adaptation placeholder
    body = re.sub(
        r"\*Fill in:[^*]*\*",
        lambda _m: adaptation,
        body,
        count=1,
    )

    body = _replace_section(
        body,
        "Evaluation",
        _render_evaluation_section(metrics, norm_baselines, repo_id, metrics_link),
    )
    body = _replace_section(
        body,
        "How to use",
        _render_how_to_use_section(
            repo_id=repo_id,
            base_model=base_model,
            gguf_repo_id=gguf_repo_id,
            revision=revision,
        ),
    )
    body = _replace_section(
        body,
        "Citation",
        _render_citation_section(repo_id),
    )

    rendered = f"{yaml_block}\n\n{body.strip()}\n"

    leftover = find_unfilled_placeholders(rendered)
    if leftover:
        details = "\n  - ".join(leftover)
        raise PlaceholderError(
            f"Refusing to emit model card: unfilled template placeholders remain:\n  - {details}"
        )

    return rendered


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--template", default=DEFAULT_TEMPLATE, help="Path to model-card-template.md")
    ap.add_argument("--metrics", required=True, help="Path to fine-tuned metrics.json")
    ap.add_argument("--baselines", required=True, help="Path to baselines JSON (zero-shot Qwen3-VL-2B and pix2tex)")
    ap.add_argument("--out", required=True, help="Output path for rendered README.md")
    ap.add_argument("--repo-id", default="linzialessandro/qwen3-vl-math-ocr", help="HF model repo ID")
    ap.add_argument("--gguf-repo-id", default=None, help="HF GGUF repo ID (default: <repo-id>-GGUF)")
    ap.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    ap.add_argument("--dataset", default=DEFAULT_DATASET)
    ap.add_argument("--revision", default="main")
    ap.add_argument("--adaptation", default=DEFAULT_ADAPTATION)
    ap.add_argument("--metrics-link", default=DEFAULT_METRICS_LINK)
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    with open(a.template, encoding="utf-8") as f:
        template_text = f.read()
    with open(a.metrics, encoding="utf-8") as f:
        metrics = json.load(f)
    with open(a.baselines, encoding="utf-8") as f:
        baselines = json.load(f)

    gguf_repo = a.gguf_repo_id if a.gguf_repo_id is not None else f"{a.repo_id}-GGUF"
    rendered = render_model_card(
        template_text,
        metrics,
        baselines,
        repo_id=a.repo_id,
        base_model=a.base_model,
        dataset=a.dataset,
        gguf_repo_id=gguf_repo,
        revision=a.revision,
        adaptation=a.adaptation,
        metrics_link=a.metrics_link,
    )

    out_dir = os.path.dirname(os.path.abspath(a.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(rendered)
    print(f"Wrote model card to {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
