#!/usr/bin/env python3
"""Merge a LoRA adapter into Qwen3-VL-2B-Instruct and export GGUF + mmproj.

    python scripts/export_gguf.py \
        --adapter ckpt/adapter \
        --out export/gguf \
        --llama-cpp /path/to/llama.cpp \
        --dry-run

Steps performed (unless ``--dry-run`` is passed):
1. Load ``Qwen/Qwen3-VL-2B-Instruct`` and the LoRA adapter, merge weights with
   PEFT ``merge_and_unload()``, and save a standard Hugging Face checkpoint.
2. Convert the merged language weights to F16 GGUF via ``convert_hf_to_gguf.py``.
3. Convert the vision projector to an mmproj GGUF via
   ``convert_hf_to_gguf.py --mmproj``.
4. Quantize the F16 language GGUF with ``llama-quantize`` (default: Q4_K_M and
   Q8_0) and optionally remove the intermediate F16 file.
"""
import argparse
import os
import shlex
import shutil
import subprocess
import sys

DEFAULT_BASE_MODEL = "Qwen/Qwen3-VL-2B-Instruct"
DEFAULT_NAME = "qwen3-vl-math-ocr"
DEFAULT_QUANTS = ("Q4_K_M", "Q8_0")


def resolve_quantize_bin(llama_cpp_dir, quantize_bin=None):
    """Locate the llama-quantize binary."""
    if quantize_bin:
        return quantize_bin
    candidates = [
        os.path.join(llama_cpp_dir, "build", "bin", "llama-quantize"),
        os.path.join(llama_cpp_dir, "llama-quantize"),
    ]
    for path in candidates:
        if os.path.isfile(path) and os.access(path, os.X_OK):
            return path
    found = shutil.which("llama-quantize")
    return found or candidates[0]


def plan_export(
    *,
    base_model,
    adapter,
    out_dir,
    llama_cpp_dir,
    name=DEFAULT_NAME,
    merged_dir=None,
    skip_merge=False,
    quants=DEFAULT_QUANTS,
    mmproj_outtype="f16",
    keep_f16=False,
    python_exe=sys.executable,
    quantize_bin=None,
):
    """Build the ordered export plan without touching disk or loading models."""
    merged = merged_dir or os.path.join(out_dir, "merged")
    converter = os.path.join(llama_cpp_dir, "convert_hf_to_gguf.py")
    qbin = resolve_quantize_bin(llama_cpp_dir, quantize_bin)

    f16_path = os.path.join(out_dir, f"{name}-f16.gguf")
    mmproj_path = os.path.join(out_dir, f"{name}-mmproj-{mmproj_outtype}.gguf")

    commands = [
        (
            "convert-text-f16",
            [python_exe, converter, merged, "--outtype", "f16", "--outfile", f16_path],
        ),
        (
            "convert-mmproj",
            [
                python_exe,
                converter,
                "--mmproj",
                merged,
                "--outtype",
                mmproj_outtype,
                "--outfile",
                mmproj_path,
            ],
        ),
    ]

    quant_outputs = {}
    for q in quants:
        q_upper = q.upper()
        q_path = os.path.join(out_dir, f"{name}-{q_upper}.gguf")
        quant_outputs[q_upper] = q_path
        commands.append(
            (f"quantize-{q_upper}", [qbin, f16_path, q_path, q_upper])
        )

    return {
        "merge": None if skip_merge else {
            "base_model": base_model,
            "adapter": adapter,
            "merged_dir": merged,
        },
        "merged_dir": merged,
        "f16_path": f16_path,
        "mmproj_path": mmproj_path,
        "quant_outputs": quant_outputs,
        "remove_f16": (not keep_f16) and bool(quants),
        "commands": commands,
    }


def merge_adapter(base_model, adapter, merged_dir, dtype="bf16"):
    """Merge a PEFT LoRA adapter into the base VLM and save as an HF directory."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    dt = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype]
    os.makedirs(merged_dir, exist_ok=True)
    proc = AutoProcessor.from_pretrained(adapter or base_model)
    model = AutoModelForImageTextToText.from_pretrained(base_model, dtype=dt)
    model = PeftModel.from_pretrained(model, adapter)
    model = model.merge_and_unload()
    model.save_pretrained(merged_dir, safe_serialization=True)
    proc.save_pretrained(merged_dir)


def print_plan(plan):
    step = 1
    if plan["merge"] is not None:
        m = plan["merge"]
        print(
            f"# [{step}] Merge LoRA adapter {m['adapter']} into {m['base_model']} -> {m['merged_dir']}"
        )
        step += 1
    else:
        print(f"# Using existing merged HF checkpoint: {plan['merged_dir']}")

    for label, cmd in plan["commands"]:
        print(f"# [{step}] {label}")
        print(shlex.join(cmd))
        step += 1

    if plan["remove_f16"]:
        print(f"# [{step}] cleanup intermediate F16 GGUF")
        print(shlex.join(["rm", "-f", plan["f16_path"]]))


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    ap.add_argument("--adapter", default=None, help="Local path or Hub ID of the LoRA adapter")
    ap.add_argument("--out", required=True, help="Output directory for GGUF artifacts")
    ap.add_argument("--name", default=DEFAULT_NAME, help="Filename prefix for GGUF outputs")
    ap.add_argument("--merged-dir", default=None, help="Directory for merged HF weights (default: <out>/merged)")
    ap.add_argument("--skip-merge", action="store_true", help="Use an existing --merged-dir without merging")
    ap.add_argument("--llama-cpp", default="./llama.cpp", help="Path to a recent llama.cpp checkout")
    ap.add_argument("--quantize-bin", default=None, help="Path to llama-quantize binary")
    ap.add_argument("--quants", nargs="+", default=list(DEFAULT_QUANTS), help="Quantization types (e.g. Q4_K_M Q8_0)")
    ap.add_argument("--mmproj-outtype", default="f16", choices=["f16", "q8_0"])
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--keep-f16", action="store_true", help="Keep intermediate F16 language GGUF after quantization")
    ap.add_argument("--dry-run", action="store_true", help="Print planned steps and commands without running them")
    a = ap.parse_args(argv)
    if not a.skip_merge and not a.adapter:
        ap.error("--adapter is required unless --skip-merge is set")
    return a


def main(argv=None):
    a = parse_args(argv)
    plan = plan_export(
        base_model=a.base_model,
        adapter=a.adapter,
        out_dir=a.out,
        llama_cpp_dir=a.llama_cpp,
        name=a.name,
        merged_dir=a.merged_dir,
        skip_merge=a.skip_merge,
        quants=a.quants,
        mmproj_outtype=a.mmproj_outtype,
        keep_f16=a.keep_f16,
        quantize_bin=a.quantize_bin,
    )

    if a.dry_run:
        print_plan(plan)
        return 0

    converter = os.path.join(a.llama_cpp, "convert_hf_to_gguf.py")
    if not os.path.isfile(converter):
        raise SystemExit(f"convert_hf_to_gguf.py not found at {converter}")

    os.makedirs(a.out, exist_ok=True)
    if plan["merge"] is not None:
        merge_adapter(a.base_model, a.adapter, plan["merged_dir"], dtype=a.dtype)

    for label, cmd in plan["commands"]:
        print(f"==> {label}: {shlex.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)

    if plan["remove_f16"] and os.path.exists(plan["f16_path"]):
        os.remove(plan["f16_path"])

    print("Export complete:")
    print(f"  mmproj: {plan['mmproj_path']}")
    for q, path in plan["quant_outputs"].items():
        print(f"  {q}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
