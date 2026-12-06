"""The one instruction used for zero-shot, training and evaluation."""
import math

from PIL import Image

INSTRUCTION = (
    "Transcribe the mathematical formula in this image into LaTeX. "
    "Output only the LaTeX code, without $ signs or any explanation."
)
# Formula images are small; capping the long side keeps the vision token count
# (and so CPU time and GPU memory) low. Qwen3-VL uses 32x32-pixel patches after
# merging, so 768 px is at most 24 patches on the long side.
MAX_SIDE = 768
MIN_SIDE = 64


def prepare_image(img, max_pixels=None):
    img = img.convert("RGB")
    w, h = img.size
    s = min(1.0, MAX_SIDE / max(w, h))
    if min(w, h) * s < MIN_SIDE:
        s = MIN_SIDE / min(w, h)
        if max(w, h) * s > 2 * MAX_SIDE:
            s = 2 * MAX_SIDE / max(w, h)
    if s != 1.0:
        w, h = max(1, round(w * s)), max(1, round(h * s))
        img = img.resize((w, h), Image.BICUBIC)
    if max_pixels is not None and w * h > max_pixels:
        ps = math.sqrt(max_pixels / (w * h))
        nw = max(1, int(w * ps))
        nh = max(1, int(h * ps))
        img = img.resize((nw, nh), Image.BICUBIC)
    return img


def messages(img, answer=None):
    m = [{"role": "user", "content": [{"type": "image", "image": img},
                                       {"type": "text", "text": INSTRUCTION}]}]
    if answer is not None:
        m.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
    return m


def clean_output(text):
    t = text.strip()
    if t.startswith("```"):
        t = t.strip("`")
        if t.lower().startswith("latex"):
            t = t[5:]
    return t.strip()
