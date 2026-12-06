#!/usr/bin/env python3
"""Publish the v1 math-OCR adapter, GGUF + mmproj, and Gradio Space to Hugging Face.

Dry-run by default (prints every planned action without touching the network):

    python scripts/publish_hf.py \
        --user linzialessandro \
        --name qwen3-vl-math-ocr \
        --adapter-dir ckpt/adapter \
        --gguf-dir export/gguf \
        --metrics results/finetuned_final/metrics.json \
        --baselines results/baselines.json

Pass ``--execute`` to perform the uploads using ``HF_TOKEN`` from the environment
(never printed or logged). Repos are always created private first, artifacts are
uploaded while private, and remote file lists are verified before any visibility
change. When ``--public`` is passed (gated on fine-tuned ``exact_match`` beating
``pix2tex`` on every test set), visibility is flipped to public via
``update_repo_settings`` only after verification succeeds; if verification fails,
execution raises and all repos remain private.
"""
import argparse
import glob
import io
import json
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import build_model_card  # noqa: E402

DEFAULT_SPACE_DIR = os.path.join(ROOT, "space")
DEFAULT_TEMPLATE = build_model_card.DEFAULT_TEMPLATE
DEFAULT_BASE_MODEL = build_model_card.DEFAULT_BASE_MODEL

ADAPTER_ALLOW_PATTERNS = [
    "adapter_config.json",
    "adapter_model.safetensors",
    "chat_template.jinja",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
]
ADAPTER_IGNORE_PATTERNS = [
    "*.bin",
    "*.pt",
    "*.pth",
    "*.pkl",
    "*.pickle",
    "README.md",
    "SHA256SUMS",
]
ALLOWED_EXTRA_REPO_FILES = [".gitattributes"]
# huggingface_hub 2.6.0 SpaceHardware is a (str, Enum) whose ZERO_A10G value is
# "zero-a10g"; both create_repo(space_hardware=...) and request_space_hardware(hardware=...)
# accept the string directly. Only free-tier hardware is allowed; never request paid flavors.
DEFAULT_SPACE_HARDWARE = "cpu-basic"
FREE_SPACE_HARDWARE = frozenset({"zero-a10g", "cpu-basic"})
SPACE_EXPECTED_FILES = [
    "README.md",
    "app.py",
    "requirements.txt",
    "examples/crohme2023.png",
    "examples/im2latex.png",
    "examples/mathwriting.png",
]
SPACE_ALLOW_PATTERNS = list(SPACE_EXPECTED_FILES)
SPACE_IGNORE_PATTERNS = ["__pycache__", "__pycache__/*", "*/__pycache__/*", "*.pyc"]

_BILLING_ERROR_TOKENS = (
    "payment",
    "billing",
    "upgrade",
    "credit card",
    "402",
    "pro subscription",
    "paid",
)


class PublicGateError(ValueError):
    """Raised when --public is requested but the fine-tuned model fails the pix2tex gate."""


def _find_pix2tex_baseline(baselines):
    if not isinstance(baselines, dict):
        raise PublicGateError("baselines JSON must be a JSON object")
    for key, val in baselines.items():
        if "pix2tex" in key.lower():
            if not isinstance(val, dict) or not val:
                raise PublicGateError(f"pix2tex baseline ({key!r}) must be a non-empty object")
            return val
    raise PublicGateError("baselines JSON does not contain a pix2tex entry")


def check_public_gate(metrics, baselines):
    """Verify fine-tuned exact_match strictly beats pix2tex on every test set.

    Raises ``PublicGateError`` if any test set is missing or does not strictly
    beat pix2tex.
    """
    if not isinstance(metrics, dict) or not metrics:
        raise PublicGateError("metrics.json must be a non-empty JSON object")

    pix2tex = _find_pix2tex_baseline(baselines)
    all_sources = sorted(set(metrics.keys()) | set(pix2tex.keys()))
    failures = []

    for source in all_sources:
        if source not in metrics or "exact_match" not in metrics[source]:
            failures.append(f"{source}: missing fine-tuned exact_match")
            continue
        if source not in pix2tex or "exact_match" not in pix2tex[source]:
            failures.append(f"{source}: missing pix2tex exact_match")
            continue
        ft_em = float(metrics[source]["exact_match"])
        p2t_em = float(pix2tex[source]["exact_match"])
        if ft_em <= p2t_em:
            failures.append(
                f"{source}: fine-tuned {100.0 * ft_em:.1f}% <= pix2tex {100.0 * p2t_em:.1f}%"
            )

    if failures:
        raise PublicGateError(
            "Refusing --public: fine-tuned exact_match must beat pix2tex on every test set:\n  - "
            + "\n  - ".join(failures)
        )


def collect_gguf_files(gguf_dir, *, require_exists=False):
    """Return sorted top-level *.gguf files from scripts/export_gguf.py output dir."""
    if not os.path.isdir(gguf_dir):
        if require_exists:
            raise FileNotFoundError(f"GGUF directory does not exist: {gguf_dir}")
        return []

    files = sorted(
        p for p in glob.glob(os.path.join(gguf_dir, "*.gguf")) if os.path.isfile(p)
    )
    if require_exists:
        mmproj = [p for p in files if "mmproj" in os.path.basename(p).lower()]
        lang = [p for p in files if "mmproj" not in os.path.basename(p).lower()]
        if not lang:
            raise FileNotFoundError(f"No language .gguf file found in {gguf_dir}")
        if not mmproj:
            raise FileNotFoundError(f"No mmproj .gguf file found in {gguf_dir}")
    return files


def build_gguf_readme(adapter_repo, gguf_repo, gguf_files, base_model=DEFAULT_BASE_MODEL):
    """Build a CC BY-NC-SA 4.0 README.md for the GGUF repository."""
    names = [os.path.basename(p) for p in gguf_files]
    mmproj = next((n for n in names if "mmproj" in n.lower()), f"{adapter_repo.split('/')[-1]}-mmproj-f16.gguf")
    lang = next((n for n in names if "mmproj" not in n.lower()), f"{adapter_repo.split('/')[-1]}-Q4_K_M.gguf")
    file_list = "\n".join(f"- `{n}`" for n in names) if names else f"- `{lang}`\n- `{mmproj}`"
    return "\n".join([
        "---",
        "language:",
        "  - en",
        f"license: {build_model_card.DEFAULT_LICENSE}",
        f"pipeline_tag: {build_model_card.DEFAULT_PIPELINE_TAG}",
        f"base_model: {base_model}",
        "tags:",
        "  - qwen3-vl",
        "  - gguf",
        "  - math-ocr",
        "  - latex",
        "  - handwriting",
        "  - ocr",
        "datasets:",
        f"  - {build_model_card.DEFAULT_DATASET}",
        "---",
        "",
        f"# {gguf_repo}",
        "",
        f"GGUF and vision projector (`mmproj`) exports of the LoRA adapter "
        f"[`{adapter_repo}`](https://huggingface.co/{adapter_repo}) merged into "
        f"[`{base_model}`](https://huggingface.co/{base_model}), "
        "produced by `scripts/export_gguf.py`.",
        "",
        "## Files",
        "",
        file_list,
        "",
        "## Usage (llama.cpp)",
        "",
        "```bash",
        "llama-mtmd-cli \\",
        f"  -m {lang} \\",
        f"  --mmproj {mmproj} \\",
        "  --image formula.png \\",
        "  -c 4096 --image-max-tokens 1024 \\",
        "  --temp 0 \\",
        '  -p "Transcribe the mathematical formula in this image into LaTeX. Output only the LaTeX code, without $ signs or any explanation."',
        "```",
        "",
        "## Caveats",
        "",
        "- Single cropped formulas only; not a general document OCR system.",
        "- Not a homework or exam solver (transcribes formulas as written, does not solve them).",
        "- Trained on digital ink and scans; expect a drop on phone photos.",
        "- LaTeX compile-rate is not the same as a correct formula.",
        "",
        "## License",
        "",
        f"CC BY-NC-SA 4.0 (non-commercial, attribution, share-alike). "
        f"Base model [`{base_model}`](https://huggingface.co/{base_model}) is Apache-2.0.",
        "",
    ])


def _validate_space_hardware(hardware):
    if hardware not in FREE_SPACE_HARDWARE:
        raise ValueError(
            f"Refusing non-free Space hardware {hardware!r}; only {sorted(FREE_SPACE_HARDWARE)} allowed"
        )


def _is_billing_error(message):
    low = message.lower()
    return any(tok in low for tok in _BILLING_ERROR_TOKENS)


def _space_actions(
    *,
    space_repo,
    adapter_repo,
    space_dir,
    base_model,
    space_hardware,
):
    actions = [
        {
            "action": "create_repo",
            "repo_id": space_repo,
            "repo_type": "space",
            "space_sdk": "gradio",
            "space_hardware": space_hardware,
            "private": True,
        },
        {
            "action": "upload_folder",
            "repo_id": space_repo,
            "repo_type": "space",
            "folder_path": space_dir,
            "allow_patterns": list(SPACE_ALLOW_PATTERNS),
            "ignore_patterns": list(SPACE_IGNORE_PATTERNS),
        },
        {
            "action": "verify_repo_files",
            "repo_id": space_repo,
            "repo_type": "space",
            "expected_files": list(SPACE_EXPECTED_FILES),
            "allowed_extra_files": list(ALLOWED_EXTRA_REPO_FILES),
        },
        {
            "action": "add_space_variable",
            "repo_id": space_repo,
            "key": "ADAPTER_REPO_ID",
            "value": adapter_repo,
        },
    ]
    if base_model != DEFAULT_BASE_MODEL:
        actions.append({
            "action": "add_space_variable",
            "repo_id": space_repo,
            "key": "BASE_MODEL_ID",
            "value": base_model,
        })
    actions.append({
        "action": "request_space_hardware",
        "repo_id": space_repo,
        "hardware": space_hardware,
    })
    return actions


def build_plan(
    *,
    user,
    name,
    adapter_dir=None,
    gguf_dir=None,
    space_dir=DEFAULT_SPACE_DIR,
    space_name=None,
    base_model=DEFAULT_BASE_MODEL,
    public=False,
    require_paths=False,
    skip_space=False,
    space_only=False,
    space_hardware=DEFAULT_SPACE_HARDWARE,
):
    """Build the ordered release plan without touching the network or reading HF_TOKEN."""
    if space_only and skip_space:
        raise ValueError("--space-only cannot be combined with --skip-space")
    if not skip_space:
        _validate_space_hardware(space_hardware)

    adapter_repo = f"{user}/{name}"
    gguf_repo = f"{user}/{name}-GGUF"
    space_repo = f"{user}/{space_name or name}"
    private = not public

    if space_only:
        if require_paths and not os.path.isdir(space_dir):
            raise FileNotFoundError(f"Space directory does not exist: {space_dir}")
        actions = _space_actions(
            space_repo=space_repo,
            adapter_repo=adapter_repo,
            space_dir=space_dir,
            base_model=base_model,
            space_hardware=space_hardware,
        )
        if public:
            actions.append({
                "action": "update_repo_settings",
                "repo_id": space_repo,
                "repo_type": "space",
                "private": False,
            })
        return {
            "adapter_repo": adapter_repo,
            "gguf_repo": gguf_repo,
            "space_repo": space_repo,
            "space_hardware": space_hardware,
            "space_only": True,
            "private": private,
            "gguf_files": [],
            "actions": actions,
        }

    if require_paths:
        if not adapter_dir or not os.path.isdir(adapter_dir):
            raise FileNotFoundError(f"Adapter directory does not exist: {adapter_dir}")
        if not skip_space and not os.path.isdir(space_dir):
            raise FileNotFoundError(f"Space directory does not exist: {space_dir}")

    gguf_files = collect_gguf_files(gguf_dir, require_exists=require_paths)
    adapter_expected = list(ADAPTER_ALLOW_PATTERNS) + ["README.md"]
    gguf_expected = (
        [os.path.basename(p) for p in gguf_files] if gguf_files else ["*.gguf"]
    ) + ["README.md"]

    actions = [
        {
            "action": "create_repo",
            "repo_id": adapter_repo,
            "repo_type": "model",
            "private": True,
        },
        {
            "action": "upload_folder",
            "repo_id": adapter_repo,
            "repo_type": "model",
            "folder_path": adapter_dir,
            "allow_patterns": list(ADAPTER_ALLOW_PATTERNS),
        },
        {
            "action": "upload_file",
            "repo_id": adapter_repo,
            "repo_type": "model",
            "path_in_repo": "README.md",
            "source": "rendered-model-card",
        },
        {
            "action": "verify_repo_files",
            "repo_id": adapter_repo,
            "repo_type": "model",
            "expected_files": adapter_expected,
            "allowed_extra_files": list(ALLOWED_EXTRA_REPO_FILES),
        },
        {
            "action": "create_repo",
            "repo_id": gguf_repo,
            "repo_type": "model",
            "private": True,
        },
    ]

    if gguf_files:
        for path in gguf_files:
            actions.append({
                "action": "upload_file",
                "repo_id": gguf_repo,
                "repo_type": "model",
                "path_in_repo": os.path.basename(path),
                "source": path,
            })
    else:
        actions.append({
            "action": "upload_file",
            "repo_id": gguf_repo,
            "repo_type": "model",
            "path_in_repo": "*.gguf",
            "source": os.path.join(gguf_dir, "*.gguf"),
        })

    actions.extend([
        {
            "action": "upload_file",
            "repo_id": gguf_repo,
            "repo_type": "model",
            "path_in_repo": "README.md",
            "source": "rendered-gguf-card",
        },
        {
            "action": "verify_repo_files",
            "repo_id": gguf_repo,
            "repo_type": "model",
            "expected_files": gguf_expected,
            "allowed_extra_files": list(ALLOWED_EXTRA_REPO_FILES),
        },
    ])

    if not skip_space:
        actions.extend(
            _space_actions(
                space_repo=space_repo,
                adapter_repo=adapter_repo,
                space_dir=space_dir,
                base_model=base_model,
                space_hardware=space_hardware,
            )
        )

    if public:
        actions.extend([
            {
                "action": "update_repo_settings",
                "repo_id": adapter_repo,
                "repo_type": "model",
                "private": False,
            },
            {
                "action": "update_repo_settings",
                "repo_id": gguf_repo,
                "repo_type": "model",
                "private": False,
            },
        ])
        if not skip_space:
            actions.append({
                "action": "update_repo_settings",
                "repo_id": space_repo,
                "repo_type": "space",
                "private": False,
            })

    return {
        "adapter_repo": adapter_repo,
        "gguf_repo": gguf_repo,
        "space_repo": space_repo,
        "space_hardware": space_hardware if not skip_space else None,
        "space_only": False,
        "private": private,
        "gguf_files": gguf_files,
        "actions": actions,
    }


def format_plan(plan):
    """Format every planned action as human-readable lines."""
    visibility = "public" if not plan["private"] else "private"
    lines = [
        f"Release plan ({visibility}, dry-run; pass --execute to publish):",
    ]
    if not plan.get("space_only"):
        lines.append(f"  adapter repo : {plan['adapter_repo']} (model, {visibility})")
        lines.append(f"  gguf repo    : {plan['gguf_repo']} (model, {visibility})")
    if any(a.get("repo_type") == "space" for a in plan["actions"]):
        hw = plan.get("space_hardware") or DEFAULT_SPACE_HARDWARE
        lines.append(
            f"  space repo   : {plan['space_repo']} (space/gradio, hardware={hw}, {visibility})"
        )
    lines.append("Planned actions:")
    for idx, step in enumerate(plan["actions"], start=1):
        kind = step["action"]
        if kind == "create_repo":
            sdk = f", sdk={step['space_sdk']}" if "space_sdk" in step else ""
            hw = f", hardware={step['space_hardware']}" if "space_hardware" in step else ""
            vis = "private" if step["private"] else "public"
            lines.append(
                f"  [{idx}] create_repo {step['repo_id']} (type={step['repo_type']}, visibility={vis}{sdk}{hw})"
            )
        elif kind == "upload_folder":
            extras = []
            if step.get("allow_patterns"):
                extras.append(f"allow_patterns={step['allow_patterns']}")
            if step.get("ignore_patterns"):
                extras.append(f"ignore_patterns={step['ignore_patterns']}")
            extra = (", " + ", ".join(extras)) if extras else ""
            lines.append(
                f"  [{idx}] upload_folder {step['folder_path']} -> {step['repo_id']} "
                f"(type={step['repo_type']}{extra})"
            )
        elif kind == "upload_file":
            lines.append(
                f"  [{idx}] upload_file {step['source']} -> {step['repo_id']}:{step['path_in_repo']} "
                f"(type={step['repo_type']})"
            )
        elif kind == "verify_repo_files":
            lines.append(
                f"  [{idx}] verify_repo_files {step['repo_id']} "
                f"(type={step['repo_type']}, expected={step['expected_files']})"
            )
        elif kind == "update_repo_settings":
            vis = "private" if step["private"] else "public"
            lines.append(
                f"  [{idx}] update_repo_settings {step['repo_id']} "
                f"(type={step['repo_type']}, visibility={vis})"
            )
        elif kind == "add_space_variable":
            lines.append(
                f"  [{idx}] add_space_variable {step['repo_id']} {step['key']}={step['value']}"
            )
        elif kind == "request_space_hardware":
            lines.append(
                f"  [{idx}] request_space_hardware {step['repo_id']} (hardware={step['hardware']})"
            )
    return "\n".join(lines)


def _scrub_secret(text, secret):
    if not secret:
        return text
    return text.replace(secret, "[REDACTED]")


def execute_plan(plan, *, model_card_text=None, gguf_card_text=None, token, api=None):
    """Execute the release plan via huggingface_hub.HfApi.

    ``token`` is passed only to ``HfApi(token=token)`` and is never printed or
    logged. Any exception message is scrubbed so the token cannot leak.
    """
    if not token:
        raise ValueError("HF_TOKEN is required to execute publish")

    if api is None:
        from huggingface_hub import HfApi
        api = HfApi(token=token)

    try:
        for step in plan["actions"]:
            kind = step["action"]
            if kind == "create_repo":
                kwargs = {
                    "repo_id": step["repo_id"],
                    "repo_type": step["repo_type"],
                    "private": step["private"],
                    "exist_ok": True,
                }
                if "space_sdk" in step:
                    kwargs["space_sdk"] = step["space_sdk"]
                if "space_hardware" in step:
                    _validate_space_hardware(step["space_hardware"])
                    kwargs["space_hardware"] = step["space_hardware"]
                api.create_repo(**kwargs)
                print(
                    f"created/verified {step['repo_type']} repo {step['repo_id']} "
                    f"({'private' if step['private'] else 'public'})",
                    flush=True,
                )
            elif kind == "upload_folder":
                allow = step.get("allow_patterns")
                ignore = step.get("ignore_patterns")
                if allow is None and ignore is None:
                    if step["repo_type"] == "space":
                        allow = list(SPACE_ALLOW_PATTERNS)
                        ignore = list(SPACE_IGNORE_PATTERNS)
                    elif step["repo_type"] == "model":
                        allow = list(ADAPTER_ALLOW_PATTERNS)
                kwargs = {
                    "folder_path": step["folder_path"],
                    "repo_id": step["repo_id"],
                    "repo_type": step["repo_type"],
                }
                if allow:
                    kwargs["allow_patterns"] = allow
                if ignore:
                    kwargs["ignore_patterns"] = ignore
                api.upload_folder(**kwargs)
                print(f"uploaded folder {step['folder_path']} -> {step['repo_id']}", flush=True)
            elif kind == "upload_file":
                src = step["source"]
                if src == "rendered-model-card":
                    payload = io.BytesIO(model_card_text.encode("utf-8"))
                elif src == "rendered-gguf-card":
                    payload = io.BytesIO(gguf_card_text.encode("utf-8"))
                else:
                    payload = src
                api.upload_file(
                    path_or_fileobj=payload,
                    path_in_repo=step["path_in_repo"],
                    repo_id=step["repo_id"],
                    repo_type=step["repo_type"],
                )
                print(
                    f"uploaded file {step['path_in_repo']} -> {step['repo_id']}",
                    flush=True,
                )
            elif kind == "verify_repo_files":
                remote_files = set(
                    api.list_repo_files(
                        repo_id=step["repo_id"],
                        repo_type=step["repo_type"],
                    )
                )
                expected = set(step["expected_files"])
                optional = set(step.get("allowed_extra_files", ALLOWED_EXTRA_REPO_FILES))
                unexpected = sorted(remote_files - expected - optional)
                missing = sorted(expected - remote_files)
                if unexpected or missing:
                    problems = []
                    if unexpected:
                        problems.append(f"unexpected files: {unexpected}")
                    if missing:
                        problems.append(f"missing files: {missing}")
                    raise ValueError(
                        f"Remote file verification failed for {step['repo_id']} "
                        f"({'; '.join(problems)}); leaving repo private"
                    )
                print(
                    f"verified files on {step['repo_id']} ({len(remote_files)} files)",
                    flush=True,
                )
            elif kind == "update_repo_settings":
                if hasattr(api, "update_repo_settings"):
                    api.update_repo_settings(
                        repo_id=step["repo_id"],
                        private=step["private"],
                        repo_type=step["repo_type"],
                    )
                else:
                    api.update_repo_visibility(
                        repo_id=step["repo_id"],
                        private=step["private"],
                        repo_type=step["repo_type"],
                    )
                print(
                    f"updated visibility of {step['repo_type']} repo {step['repo_id']} "
                    f"to {'private' if step['private'] else 'public'}",
                    flush=True,
                )
            elif kind == "add_space_variable":
                api.add_space_variable(
                    repo_id=step["repo_id"],
                    key=step["key"],
                    value=step["value"],
                )
                print(
                    f"set space variable {step['key']}={step['value']} on {step['repo_id']}",
                    flush=True,
                )
            elif kind == "request_space_hardware":
                hardware = step["hardware"]
                _validate_space_hardware(hardware)
                try:
                    api.request_space_hardware(
                        repo_id=step["repo_id"],
                        hardware=hardware,
                    )
                except Exception as hw_exc:
                    hw_msg = _scrub_secret(str(hw_exc), token)
                    if _is_billing_error(hw_msg):
                        raise ValueError(
                            f"Space hardware request for {hardware!r} was rejected for billing/payment "
                            f"reasons; aborting without retrying any other hardware or changing "
                            f"visibility: {hw_msg}"
                        ) from None
                    raise
                print(
                    f"requested hardware {hardware} on space {step['repo_id']}",
                    flush=True,
                )
    except Exception as exc:
        scrubbed = _scrub_secret(str(exc), token)
        raise RuntimeError(f"Hugging Face publish failed: {scrubbed}") from None


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--user", required=True, help="Hugging Face username or organization")
    ap.add_argument("--name", required=True, help="Base model repo name (GGUF repo gets -GGUF suffix)")
    ap.add_argument("--space-name", default=None, help="Space repo name (default: same as --name)")
    ap.add_argument("--adapter-dir", default=None, help="Local directory containing the LoRA adapter")
    ap.add_argument("--gguf-dir", default=None, help="Output directory from scripts/export_gguf.py")
    ap.add_argument("--space-dir", default=DEFAULT_SPACE_DIR, help="Local Space directory (default: space/)")
    ap.add_argument("--metrics", default=None, help="Path to fine-tuned metrics.json")
    ap.add_argument("--baselines", default=None, help="Path to baselines JSON (zero-shot Qwen3-VL-2B and pix2tex)")
    ap.add_argument("--template", default=DEFAULT_TEMPLATE, help="Path to model-card-template.md")
    ap.add_argument("--model-card", default=None, help="Optional pre-rendered README.md path")
    ap.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    ap.add_argument("--revision", default="main")
    space_mode = ap.add_mutually_exclusive_group()
    space_mode.add_argument("--skip-space", action="store_true", help="Do not create or update the Gradio Space")
    space_mode.add_argument("--space-only", action="store_true", help="Plan/publish only the Gradio Space")
    ap.add_argument(
        "--hardware",
        default=DEFAULT_SPACE_HARDWARE,
        choices=sorted(FREE_SPACE_HARDWARE),
        help="Free Space hardware only (default: cpu-basic). ZeroGPU (zero-a10g) if the account is eligible.",
    )
    ap.add_argument("--public", action="store_true", help="Create/update repos as public (gated on beating pix2tex)")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Print planned actions without publishing (default)")
    mode.add_argument("--execute", action="store_true", help="Create/update repos and upload artifacts")
    args = ap.parse_args(argv)
    if not args.space_only:
        missing = [
            flag
            for flag, val in (
                ("--adapter-dir", args.adapter_dir),
                ("--gguf-dir", args.gguf_dir),
                ("--metrics", args.metrics),
                ("--baselines", args.baselines),
            )
            if not val
        ]
        if missing:
            ap.error(f"the following arguments are required unless --space-only is set: {', '.join(missing)}")
    return args


def main(argv=None):
    a = parse_args(argv)
    if a.space_only:
        plan = build_plan(
            user=a.user,
            name=a.name,
            space_dir=a.space_dir,
            space_name=a.space_name,
            base_model=a.base_model,
            public=a.public,
            require_paths=a.execute,
            space_only=True,
            space_hardware=a.hardware,
        )
        if not a.execute:
            print(format_plan(plan))
            return 0
        token = os.environ.get("HF_TOKEN", "").strip()
        if not token:
            raise SystemExit("HF_TOKEN environment variable is required when --execute is passed")
        execute_plan(plan, token=token)
        return 0

    with open(a.metrics, encoding="utf-8") as f:
        metrics = json.load(f)
    with open(a.baselines, encoding="utf-8") as f:
        baselines = json.load(f)

    if a.public:
        try:
            check_public_gate(metrics, baselines)
        except PublicGateError as exc:
            raise SystemExit(str(exc))

    adapter_repo = f"{a.user}/{a.name}"
    gguf_repo = f"{a.user}/{a.name}-GGUF"

    if a.model_card:
        with open(a.model_card, encoding="utf-8") as f:
            model_card_text = f.read()
        leftover = build_model_card.find_unfilled_placeholders(model_card_text)
        if leftover:
            raise SystemExit(
                "Refusing pre-rendered model card with unfilled placeholders:\n  - "
                + "\n  - ".join(leftover)
            )
    else:
        with open(a.template, encoding="utf-8") as f:
            template_text = f.read()
        model_card_text = build_model_card.render_model_card(
            template_text,
            metrics,
            baselines,
            repo_id=adapter_repo,
            base_model=a.base_model,
            gguf_repo_id=gguf_repo,
            revision=a.revision,
            metrics_link=build_model_card.DEFAULT_METRICS_LINK,
        )

    plan = build_plan(
        user=a.user,
        name=a.name,
        adapter_dir=a.adapter_dir,
        gguf_dir=a.gguf_dir,
        space_dir=a.space_dir,
        space_name=a.space_name,
        base_model=a.base_model,
        public=a.public,
        require_paths=a.execute,
        skip_space=a.skip_space,
        space_hardware=a.hardware,
    )

    if not a.execute:
        print(format_plan(plan))
        return 0

    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        raise SystemExit("HF_TOKEN environment variable is required when --execute is passed")

    gguf_card_text = build_gguf_readme(
        adapter_repo,
        gguf_repo,
        plan["gguf_files"],
        base_model=a.base_model,
    )
    execute_plan(
        plan,
        model_card_text=model_card_text,
        gguf_card_text=gguf_card_text,
        token=token,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
