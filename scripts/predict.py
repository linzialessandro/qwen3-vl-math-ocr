#!/usr/bin/env python3
"""Run a vision-language model over test manifests and write predictions.

    python scripts/predict.py --data data/sample --out results/zero_shot_cpu \
        --model Qwen/Qwen3-VL-2B-Instruct --limit 100
    # fine-tuned: add --adapter <dir or hub id of the LoRA adapter>

Writes ``<out>/<source>.jsonl`` ({id, source, ref, hyp, seconds}) and appends
per record, so an interrupted run resumes where it stopped. Works on CPU
(bf16) and CUDA (bf16 on L4, fp16 on T4). Greedy decoding, one instruction (mathocr.prompt).
"""
import argparse
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import set_image_processor_max_pixels  # noqa: E402
from mathocr.prompt import clean_output, messages, prepare_image  # noqa: E402


def load(model_id, adapter, device, dtype, load_in_4bit=False, unsloth=False):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    dt = {"bf16": torch.bfloat16, "fp32": torch.float32, "fp16": torch.float16}[dtype]
    if unsloth:
        from unsloth import FastVisionModel
        model, proc = FastVisionModel.from_pretrained(
            adapter or model_id, load_in_4bit=load_in_4bit, dtype=dt,
        )
        FastVisionModel.for_inference(model)
        return proc, model
    proc = AutoProcessor.from_pretrained(adapter or model_id)
    if load_in_4bit:
        from transformers import BitsAndBytesConfig
        qcfg = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dt,
        )
        model = AutoModelForImageTextToText.from_pretrained(
            model_id, quantization_config=qcfg, device_map="auto",
        )
        if adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter)
        model.eval()
        return proc, model
    model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=dt)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
        model = model.merge_and_unload()
    model.to(device).eval()
    return proc, model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-VL-2B-Instruct")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--sources", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=None, help="records per source")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", default=None, choices=["bf16", "fp32", "fp16"])
    ap.add_argument("--unsloth", action="store_true", help="load through Unsloth FastVisionModel")
    ap.add_argument("--load-in-4bit", action="store_true", help="load base model in 4-bit (for 4B QLoRA on T4)")
    ap.add_argument("--max-pixels", type=int, default=None, help="optional pixel area cap for image resize and processor")
    ap.add_argument("--threads", type=int, default=None)
    a = ap.parse_args()

    import torch
    from PIL import Image

    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if a.dtype:
        dtype = a.dtype
    elif device == "cuda":  # bf16 on Ampere+ (L4), fp16 on a T4
        dtype = "bf16" if torch.cuda.get_device_capability()[0] >= 8 else "fp16"
    else:
        dtype = "bf16"
    if a.threads:
        torch.set_num_threads(a.threads)
    proc, model = load(a.model, a.adapter, device, dtype,
                       load_in_4bit=a.load_in_4bit, unsloth=a.unsloth)
    proc.tokenizer.padding_side = "left"
    if a.max_pixels is not None and hasattr(proc, "image_processor"):
        ip = proc.image_processor
        if hasattr(ip, "max_pixels"):
            set_image_processor_max_pixels(ip, a.max_pixels)
    os.makedirs(a.out, exist_ok=True)
    json.dump(vars(a) | {"device": device, "dtype": dtype, "torch": torch.__version__},
              open(os.path.join(a.out, "run_config.json"), "w"), indent=1)

    for man in sorted(glob.glob(os.path.join(a.data, f"*_{a.split}.jsonl"))):
        source = os.path.basename(man)[: -len(f"_{a.split}.jsonl")]
        if a.sources and source not in a.sources:
            continue
        recs = [json.loads(l) for l in open(man)][: a.limit]
        outp = os.path.join(a.out, f"{source}.jsonl")
        done = set()
        if os.path.exists(outp):
            done = {json.loads(l)["id"] for l in open(outp)}
        todo = [r for r in recs if r["id"] not in done]
        print(f"{source}: {len(done)} done, {len(todo)} to go", flush=True)
        with open(outp, "a") as f:
            for i in range(0, len(todo), a.batch_size):
                batch = todo[i:i + a.batch_size]
                imgs = [prepare_image(Image.open(os.path.join(a.data, r["image"])),
                                      max_pixels=a.max_pixels) for r in batch]
                inp = proc.apply_chat_template(
                    [messages(im) for im in imgs], add_generation_prompt=True, tokenize=True,
                    return_dict=True, return_tensors="pt", padding=True,
                ).to(device)
                t = time.time()
                with torch.inference_mode():
                    out = model.generate(**inp, max_new_tokens=a.max_new_tokens, do_sample=False)
                dt = (time.time() - t) / len(batch)
                gen = out[:, inp["input_ids"].shape[1]:]
                for r, g in zip(batch, gen):
                    hyp = clean_output(proc.decode(g, skip_special_tokens=True))
                    f.write(json.dumps({"id": r["id"], "source": source, "ref": r["latex"],
                                        "hyp": hyp, "seconds": round(dt, 2)}) + "\n")
                f.flush()


if __name__ == "__main__":
    main()
