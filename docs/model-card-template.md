---
language:
  - en
license: cc-by-nc-sa-4.0
library_name: transformers
pipeline_tag: image-to-text
base_model: Qwen/Qwen3-VL-4B-Instruct
base_model_relation: adapter
tags:
  - qwen3-vl
  - lora
  - qlora
  - math-ocr
  - latex
  - handwriting
  - ocr
datasets:
  - linzialessandro/math-ocr-data
model-index:
  - name: linzialessandro/qwen3-vl-math-ocr
    results:
      - task:
          type: image-to-text
          name: Handwritten math to LaTeX
        dataset:
          name: math-ocr-data (MathWriting test, n=7644)
          type: linzialessandro/math-ocr-data
        metrics:
          - type: exact_match
            value: 63.46
            name: Normalized exact match
      - task:
          type: image-to-text
          name: Handwritten math to LaTeX
        dataset:
          name: math-ocr-data (CROHME 2019 test, n=1199)
          type: linzialessandro/math-ocr-data
        metrics:
          - type: exact_match
            value: 79.98
            name: Normalized exact match
      - task:
          type: image-to-text
          name: Handwritten math to LaTeX
        dataset:
          name: math-ocr-data (CROHME 2023 test, n=2300)
          type: linzialessandro/math-ocr-data
        metrics:
          - type: exact_match
            value: 72.17
            name: Normalized exact match
      - task:
          type: image-to-text
          name: Printed math to LaTeX
        dataset:
          name: math-ocr-data (IM2LATEX-100K test, n=6787)
          type: linzialessandro/math-ocr-data
        metrics:
          - type: exact_match
            value: 79.65
            name: Normalized exact match
---

# Model card (template)

Copy this file to the Hugging Face model repo after the v2 eval, fill in
the blanks, and do not invent numbers. Code for the project:
[linzialessandro/qwen3-vl-math-ocr](https://github.com/linzialessandro/qwen3-vl-math-ocr).

## Model details

- **Base model:** [`Qwen/Qwen3-VL-4B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) (Apache-2.0, 4.4B)
- **Interactive demo:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/linzialessandro/qwen3-vl-math-ocr/blob/main/notebooks/demo.ipynb)
- **Adaptation:** Unsloth 4-bit QLoRA on `Qwen/Qwen3-VL-4B-Instruct` (`r=32`, `lora_alpha=32`, dropout 0), vision and language layers, step 4,000. Published adapter: [`linzialessandro/qwen3-vl-math-ocr`](https://huggingface.co/linzialessandro/qwen3-vl-math-ocr) at commit `2b0cfd1007467990031f1cbdefb90cdd57dcec76`.
- **Input:** an image of a handwritten or printed mathematical formula.
- **Output:** LaTeX, in the project's normalized form (`mathocr/normalize.py`). Apply `mathocr.postprocess.repair()` before compiling.
- **Intended use:** non-commercial research and personal use: transcribe a cropped formula to LaTeX. Not a general document OCR system, not a homework solver, not for student or exam work.

## Training data

Trained on [`linzialessandro/math-ocr-data`](https://huggingface.co/datasets/linzialessandro/math-ocr-data):

| Source | Train examples | License |
|---|---:|---|
| MathWriting | 36,000 | CC BY-NC-SA 4.0 |
| CROHME (2019 + 2023 forms) | 11,700 | CC BY-NC-SA 3.0 |
| IM2LATEX-100K | 16,000 | CC0 1.0 |
| **Total** | **63,700** | combination offered as CC BY-NC-SA 4.0 |

Val 23,448 / test 17,930. Training rows whose normalized formula appears in
any test set were dropped (train/test overlap 0). **HME100K is not used**
(no license stated; children's handwriting).

## Evaluation

Verified v2 step-4,000 full-test evaluation on `main` @ `607f371` with
`scripts/pilot_gate.py` and `mathocr.postprocess.repair()`, across all
17,930 unique test rows. Metrics JSON:
[`results/v2_step4000_metrics.json`](https://github.com/linzialessandro/qwen3-vl-math-ocr/blob/main/results/v2_step4000_metrics.json).

| Test set | n | Norm. EM | ≤1 tok | ≤2 tok | CER | Token ER | BLEU-4 | Compile raw | Compile repaired |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MathWriting | 7644 | 63.46% (4851/7644) | 78.19% | 85.75% | 0.0789 | 5.84% | 90.94 | 99.83% (7631/7644) | 99.83% (7631/7644) |
| CROHME 2019 | 1199 | 79.98% (959/1199) | 88.16% | 92.74% | 0.0351 | 3.39% | 94.71 | 99.83% (1197/1199) | 99.83% (1197/1199) |
| CROHME 2023 | 2300 | 72.17% (1660/2300) | 83.09% | 89.00% | 0.0528 | 5.60% | 92.50 | 99.91% (2298/2300) | 99.91% (2298/2300) |
| IM2LATEX-100K | 6787 | 79.65% (5406/6787) | 83.39% | 89.41% | 0.0286 | 2.31% | 97.13 | 98.28% (6670/6787) | 99.38% (6745/6787) |

All four benchmarks compile above 99% after `mathocr.postprocess.repair()`.
IM2LATEX-100K raw compile is 98.28%; repaired compile is 99.38% (75 fixed,
0 regressions). IM2LATEX raw normalized exact match is 79.28% (pre-PR#21
normalizer) and 79.00% (`607f371` normalizer).

## How to use

```python
from PIL import Image
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

base = "Qwen/Qwen3-VL-4B-Instruct"
adapter = "linzialessandro/qwen3-vl-math-ocr"
revision = "2b0cfd1007467990031f1cbdefb90cdd57dcec76"
model = AutoModelForImageTextToText.from_pretrained(base, dtype="auto", device_map="auto")
model = PeftModel.from_pretrained(model, adapter, revision=revision)
proc = AutoProcessor.from_pretrained(adapter, revision=revision)

prompt = (
    "Transcribe the mathematical formula in this image into LaTeX. "
    "Output only the LaTeX code, without $ signs or any explanation."
)
msgs = [{"role": "user", "content": [
    {"type": "image", "image": Image.open("formula.png")},
    {"type": "text", "text": prompt},
]}]
inp = proc.apply_chat_template(
    msgs, add_generation_prompt=True, tokenize=True,
    return_dict=True, return_tensors="pt",
).to(model.device)
out = model.generate(**inp, max_new_tokens=256, do_sample=False)
print(proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0])
```

GGUF (`linzialessandro/qwen3-vl-math-ocr-GGUF`, commit
`94f3dab68203e8381c290ea54466d9cefd97ed1b`):

```bash
llama-mtmd-cli \
  -m qwen3-vl-math-ocr-Q4_K_M.gguf \
  --mmproj qwen3-vl-math-ocr-mmproj-f16.gguf \
  --image formula.png \
  --temp 0 \
  -p "Transcribe the mathematical formula in this image into LaTeX. Output only the LaTeX code, without $ signs or any explanation."
```

## Limitations

- Trained on digital ink and scans, not phone photos of notebooks; expect
  a drop on camera shots.
- Single cropped formulas, not full pages (page-level work is later).
- Exact match underestimates visually equivalent LaTeX.
- May still confuse look-alike symbols; 63.46% exact match on MathWriting
  handwriting (the hardest set) means some formulas still need a manual check.
- Raw output can spell environment names letter by letter (`\\begin { m a t r i x }`)
  or emit broken font groups (`{\\mathcal}{X}`); apply `mathocr.postprocess.repair`
  before compiling.
- v2 is evaluated on the full test splits (17,930 images). Earlier v1 and
  zero-shot numbers used 250 and 100 images per set.

## License

This model is **CC BY-NC-SA 4.0**: non-commercial use, attribution, share
alike. Attribute MathWriting (CC BY-NC-SA 4.0), CROHME (CC BY-NC-SA 3.0),
IM2LATEX-100K, and the Qwen team.
The training code is MIT; the Qwen3-VL-4B-Instruct base weights are
Apache-2.0.

## Citation

See the [dataset card](https://huggingface.co/datasets/linzialessandro/math-ocr-data)
and [linzialessandro/qwen3-vl-math-ocr](https://github.com/linzialessandro/qwen3-vl-math-ocr)
for BibTeX of the sources. To cite this model:

```bibtex
@misc{linzi2026qwen3vlmathocr,
  title        = {linzialessandro/qwen3-vl-math-ocr},
  author       = {Linzi, Alessandro},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/linzialessandro/qwen3-vl-math-ocr}}
}
```
