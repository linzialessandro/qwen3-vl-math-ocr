"""Gradio demo for handwritten/printed math OCR with Qwen3-VL-2B + LoRA.

Configuration via environment variables:
- ``BASE_MODEL_ID``: base VLM repo id (default: ``Qwen/Qwen3-VL-2B-Instruct``)
- ``ADAPTER_REPO_ID``: optional PEFT LoRA adapter repo id or local path

Compatible with Hugging Face ZeroGPU (guarded ``import spaces`` + ``@spaces.GPU``)
as well as standard GPU and CPU runtimes.
"""
import os
import re

from PIL import Image

try:
    import spaces
except ImportError:
    class _SpacesFallback:
        @staticmethod
        def GPU(fn=None, **_kwargs):
            if fn is None:
                return lambda f: f
            return fn

    spaces = _SpacesFallback()

DEFAULT_BASE_MODEL = "Qwen/Qwen3-VL-2B-Instruct"
DEFAULT_MAX_NEW_TOKENS = 128
MODEL_URL = "https://huggingface.co/linzialessandro/qwen3-vl-math-ocr"
DATASET_URL = "https://huggingface.co/datasets/linzialessandro/math-ocr-data"
INSTRUCTION = (
    "Transcribe the mathematical formula in this image into LaTeX. "
    "Output only the LaTeX code, without $ signs or any explanation."
)
MAX_SIDE = 768
MIN_SIDE = 64

APP_DIR = os.path.dirname(os.path.abspath(__file__))
EXAMPLES_DIR = os.path.join(APP_DIR, "examples")
EXAMPLES = [
    {
        "path": os.path.join(EXAMPLES_DIR, "crohme2023.png"),
        "source": "CROHME 2023",
        "split": "test",
        "id": "crohme2023-test-form_5_742_E3707",
        "reference": "C ( x , y ) = C ( x - y )",
        "license": "CC BY-NC-SA 3.0",
    },
    {
        "path": os.path.join(EXAMPLES_DIR, "im2latex.png"),
        "source": "IM2LATEX-100K",
        "split": "test",
        "id": "im2latex-test-40919510bf",
        "reference": r"\frac { \alpha ( \nu ) I ( \nu ) d \nu } { h \nu } .",
        "license": "CC0 1.0",
    },
    {
        "path": os.path.join(EXAMPLES_DIR, "mathwriting.png"),
        "source": "MathWriting",
        "split": "test",
        "id": "mathwriting-test-605ce333860b7356",
        "reference": "d , d _ { 0 } > d _ { c }",
        "license": "CC BY-NC-SA 4.0",
    },
]

_ENV_RE = re.compile(r"(\\(?:begin|end))\s*\{\s*((?:[A-Za-z*]\s*)+)\}")
_MODEL_CACHE = {}


def get_model_config():
    base_model = os.environ.get("BASE_MODEL_ID", DEFAULT_BASE_MODEL).strip() or DEFAULT_BASE_MODEL
    adapter = os.environ.get("ADAPTER_REPO_ID", "").strip() or None
    return base_model, adapter


def select_device_and_dtype(torch_mod=None):
    """Choose execution device and dtype; use fp32 on CPU and bf16 only when supported."""
    if torch_mod is None:
        import torch as torch_mod

    if torch_mod.cuda.is_available():
        if hasattr(torch_mod.cuda, "is_bf16_supported"):
            bf16_ok = bool(torch_mod.cuda.is_bf16_supported())
        else:
            bf16_ok = torch_mod.cuda.get_device_capability()[0] >= 8
        dtype = torch_mod.bfloat16 if bf16_ok else torch_mod.float16
        return "cuda", dtype
    return "cpu", torch_mod.float32


def has_gpu_runtime(torch_mod=None):
    if os.environ.get("SPACES_ZERO_GPU", "").strip() == "1":
        return True
    if torch_mod is None:
        try:
            import torch as torch_mod
        except ImportError:
            return False
    return bool(torch_mod.cuda.is_available())


def get_runtime_note(torch_mod=None):
    if has_gpu_runtime(torch_mod=torch_mod):
        return (
            "Running on GPU (ZeroGPU/CUDA). The first request may take a few seconds "
            "while the model loads."
        )
    return (
        "Note: running on CPU without CUDA — inference is slow and may take tens of "
        "seconds per formula."
    )


def prepare_image(img):
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, rgba).convert("RGB")
    else:
        img = img.convert("RGB")
    w, h = img.size
    s = min(1.0, MAX_SIDE / max(w, h))
    if min(w, h) * s < MIN_SIDE:
        s = MIN_SIDE / min(w, h)
        if max(w, h) * s > 2 * MAX_SIDE:
            s = 2 * MAX_SIDE / max(w, h)
    if s != 1.0:
        img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)
    return img


def extract_image(value):
    """Accept a PIL Image, filepath, or Gradio Sketchpad/ImageEditor dict."""
    if value is None:
        return None
    if isinstance(value, dict):
        img = value.get("composite") or value.get("background")
        if img is None:
            return None
        value = img
    if isinstance(value, str):
        return Image.open(value)
    if isinstance(value, Image.Image):
        return value
    return Image.fromarray(value)


def clean_output(text):
    t = (text or "").strip()
    if t.startswith("```"):
        t = t.strip("`")
        if t.lower().startswith("latex"):
            t = t[5:]
    return t.strip()


def repair_latex(latex):
    return _ENV_RE.sub(lambda m: m.group(1) + "{" + re.sub(r"\s+", "", m.group(2)) + "}", latex)


def format_preview(latex):
    body = (latex or "").strip()
    if not body:
        return "_No LaTeX output._"
    return f"$$\n{body}\n$$"


def format_examples_attribution():
    items = [
        f"- **{ex['source']}** (`split={ex['split']}`, id `{ex['id']}`, {ex['license']})"
        for ex in EXAMPLES
    ]
    return (
        f"Example images come from held-out public test splits in "
        f"[`linzialessandro/math-ocr-data`]({DATASET_URL}):\n" + "\n".join(items)
    )


def load_model(base_model_id=None, adapter_repo_id=None):
    if base_model_id is None:
        base_model_id, env_adapter = get_model_config()
        if adapter_repo_id is None:
            adapter_repo_id = env_adapter

    key = (base_model_id, adapter_repo_id)
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]

    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    device, dtype = select_device_and_dtype(torch)

    proc = AutoProcessor.from_pretrained(adapter_repo_id or base_model_id)
    model = AutoModelForImageTextToText.from_pretrained(base_model_id, dtype=dtype)
    if adapter_repo_id:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_repo_id)
        model = model.merge_and_unload()
    model.to(device).eval()
    _MODEL_CACHE[key] = (proc, model, device)
    return proc, model, device


@spaces.GPU
def transcribe(image_input, max_new_tokens=DEFAULT_MAX_NEW_TOKENS):
    img = extract_image(image_input)
    if img is None:
        return "", "_Upload or draw a formula first._"

    import torch

    proc, model, device = load_model()
    prepped = prepare_image(img)
    msgs = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": prepped},
                {"type": "text", "text": INSTRUCTION},
            ],
        }
    ]
    inp = proc.apply_chat_template(
        [msgs],
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        padding=True,
    ).to(device)
    with torch.inference_mode():
        out = model.generate(**inp, max_new_tokens=int(max_new_tokens), do_sample=False)
    gen = out[0, inp["input_ids"].shape[1]:]
    latex = repair_latex(clean_output(proc.decode(gen, skip_special_tokens=True)))
    return latex, format_preview(latex)


def build_demo():
    import gradio as gr

    latex_delimiters = [
        {"left": "$$", "right": "$$", "display": True},
        {"left": "$", "right": "$", "display": False},
    ]

    with gr.Blocks(title="Math OCR (Qwen3-VL-2B)") as demo:
        gr.Markdown(
            "# Handwritten & Printed Math to LaTeX\n"
            f"Fine-tuned LoRA adapter [`linzialessandro/qwen3-vl-math-ocr`]({MODEL_URL}) "
            f"on base model [`{DEFAULT_BASE_MODEL}`](https://huggingface.co/{DEFAULT_BASE_MODEL}). "
            "Upload a cropped formula image or draw one on the pad to transcribe it to LaTeX.\n\n"
            f"_{get_runtime_note()}_"
        )
        with gr.Row():
            with gr.Column():
                with gr.Tabs():
                    with gr.Tab("Upload"):
                        upload_img = gr.Image(type="pil", label="Formula image")
                        upload_btn = gr.Button("Transcribe uploaded image", variant="primary")
                        gr.Examples(
                            examples=[[ex["path"]] for ex in EXAMPLES],
                            inputs=[upload_img],
                            label="Example test formulas",
                        )
                    with gr.Tab("Draw"):
                        draw_pad = gr.Sketchpad(
                            type="pil",
                            label="Draw a formula",
                            canvas_size=(640, 240),
                        )
                        draw_btn = gr.Button("Transcribe drawing", variant="primary")
            with gr.Column():
                latex_out = gr.Code(label="LaTeX", language="latex")
                preview_out = gr.Markdown(
                    label="Rendered preview",
                    latex_delimiters=latex_delimiters,
                )

        gr.Markdown(format_examples_attribution())

        upload_btn.click(fn=transcribe, inputs=[upload_img], outputs=[latex_out, preview_out])
        draw_btn.click(fn=transcribe, inputs=[draw_pad], outputs=[latex_out, preview_out])

    return demo


if __name__ == "__main__":
    build_demo().launch()
