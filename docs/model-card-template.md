---
language:
  - en
license: cc-by-nc-sa-4.0
library_name: transformers
pipeline_tag: image-to-text
base_model: Qwen/Qwen3-VL-2B-Instruct
base_model_relation: adapter
tags:
  - qwen3-vl
  - lora
  - math-ocr
  - latex
  - handwriting
  - ocr
datasets:
  - linzialessandro/math-ocr-data
# Fill after the v1 eval and upload:
# model-index:
#   - name: <repo>
#     results:
#       - task:
#           type: image-to-text
#           name: Handwritten math to LaTeX
#         dataset:
#           name: math-ocr-data (MathWriting test, n=100 or full)
#           type: linzialessandro/math-ocr-data
#         metrics:
#           - type: exact_match
#             value: # fill
#             name: Normalized exact match
---

# Model card (template)

Copy this file to the Hugging Face model repo after the v1 eval, fill in
the blanks, and do not invent numbers. Code for the project:
[linzialessandro/qwen3-vl-math-ocr](https://github.com/linzialessandro/qwen3-vl-math-ocr).

## Model details

- **Base model:** [`Qwen/Qwen3-VL-2B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) (Apache-2.0, 2.1B)
- **Interactive demo:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/linzialessandro/qwen3-vl-math-ocr/blob/main/notebooks/demo.ipynb)
- **Adaptation:** *Fill in: rank, alpha, target modules, steps, batch size, learning rate, schedule, max length, checkpoint.*
- **Input:** an image of a handwritten or printed mathematical formula.
- **Output:** LaTeX, in the project's normalized form (`mathocr/normalize.py`).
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

*Fill in after the held-out eval. Until then, the only published numbers
are the zero-shot CPU baseline in the GitHub README (100 images per
source): Qwen3-VL-2B-Instruct exact match 32% MathWriting, 53% CROHME 2019,
55% CROHME 2023, 52% IM2LATEX-100K.*

Report at least: split and `n`, normalized exact match, CER, compile rate,
and (when it exists) the render-check score. Link the `results/` JSON.

## How to use

*Fill in a short `transformers` + PEFT snippet, and a llama.cpp / GGUF
command if a quantized build is published. Name the exact revision.*

## Limitations

- Trained on digital ink and scans, not phone photos of notebooks; expect
  a drop on camera shots.
- Single cropped formulas, not full pages (page-level work is later).
- Exact match underestimates visually equivalent LaTeX.
- May still confuse look-alike symbols; about 44% exact match on MathWriting handwriting (the hardest set) means roughly half of such formulas need a manual check.
- Raw output can spell environment names letter by letter (`\\begin { m a t r i x }`); apply `mathocr.postprocess.repair` before compiling.
- Evaluated on 250 images per set only; the baselines use 100.

## License

This model is **CC BY-NC-SA 4.0**: non-commercial use, attribution, share
alike. Attribute MathWriting, CROHME, IM2LATEX-100K, and the Qwen team.
The training code is MIT; the Qwen3-VL-2B-Instruct base weights are
Apache-2.0.

## Citation

See the [dataset card](https://huggingface.co/datasets/linzialessandro/math-ocr-data)
and [linzialessandro/qwen3-vl-math-ocr](https://github.com/linzialessandro/qwen3-vl-math-ocr)
for BibTeX of the sources. Add this model's own citation once it is
published.
