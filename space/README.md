---
title: Math OCR (Qwen3-VL-2B)
emoji: 📐
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.23.0
app_file: app.py
suggested_hardware: cpu-basic
license: cc-by-nc-sa-4.0
---

# Math OCR (`qwen3-vl-math-ocr`)

Turn an uploaded or hand-drawn image of a mathematical formula into LaTeX,
with a live rendered preview.

- **Fine-tuned adapter:** [`linzialessandro/qwen3-vl-math-ocr`](https://huggingface.co/linzialessandro/qwen3-vl-math-ocr)
- **Base model:** [`Qwen/Qwen3-VL-2B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct)
- **Training dataset:** [`linzialessandro/math-ocr-data`](https://huggingface.co/datasets/linzialessandro/math-ocr-data)

## Configuration

Set the following Space environment variables to configure the model:

- `BASE_MODEL_ID` (optional, default: `Qwen/Qwen3-VL-2B-Instruct`)
- `ADAPTER_REPO_ID` (optional, set to `linzialessandro/qwen3-vl-math-ocr`; if
  unset, the base model runs zero-shot)

This Space runs on Hugging Face **CPU Basic** (free). Inference is slow
(often tens of seconds per image). The app also supports ZeroGPU (`zero-a10g`)
and CUDA when those are available: it uses `@spaces.GPU` with a guarded
`import spaces` fallback, and fp32 on CPU.

## Bundled example images

All example images in `examples/` come from held-out public test splits of
[`linzialessandro/math-ocr-data`](https://huggingface.co/datasets/linzialessandro/math-ocr-data):

| File | Source | Split | Example ID | License |
|---|---|---|---|---|
| `examples/crohme2023.png` | CROHME 2023 | `test` | `crohme2023-test-form_5_742_E3707` | CC BY-NC-SA 3.0 |
| `examples/im2latex.png` | IM2LATEX-100K | `test` | `im2latex-test-40919510bf` | CC0 1.0 |
| `examples/mathwriting.png` | MathWriting | `test` | `mathwriting-test-605ce333860b7356` | CC BY-NC-SA 4.0 |

## License and attribution

- Space and fine-tuned weights: **CC BY-NC-SA 4.0** (non-commercial,
  share-alike).
- Base model: `Qwen/Qwen3-VL-2B-Instruct` (Apache-2.0).
- Training data sources: MathWriting (CC BY-NC-SA 4.0), CROHME (CC BY-NC-SA
  3.0), and IM2LATEX-100K (CC0 1.0).
