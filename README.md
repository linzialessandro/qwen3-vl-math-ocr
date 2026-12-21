# qwen3-vl-math-ocr

A photo of handwritten math, back as LaTeX — a small open vision-language
model, trained on public data with free Colab compute.

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Dataset](https://img.shields.io/badge/Hugging%20Face-math--ocr--data-ffcc00?logo=huggingface&logoColor=white)](https://huggingface.co/datasets/linzialessandro/math-ocr-data)
[![Model](https://img.shields.io/badge/Hugging%20Face-qwen3--vl--math--ocr-ffcc00?logo=huggingface&logoColor=white)](https://huggingface.co/linzialessandro/qwen3-vl-math-ocr)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/linzialessandro/qwen3-vl-math-ocr/blob/main/notebooks/demo.ipynb)

<p align="center">
  <img src="docs/assets/hero.png" alt="Six test formulas from the public dataset (MathWriting, CROHME 2023, IM2LATEX-100K) shown next to their gold LaTeX labels." width="100%">
</p>

<p align="center"><sub>Six held-out test images from <a href="https://huggingface.co/datasets/linzialessandro/math-ocr-data">linzialessandro/math-ocr-data</a>, with the gold LaTeX under each one. The strip is built by <code>scripts/make_hero.py</code>.</sub></p>

The training set, the code, and the model card are public. Every number below comes from a tracked file in this repository.

## Results

Normalized exact match / render match (rendered images of reference and
prediction agree), %. The v1 fine-tuned model is scored on the first 250 test
images per source; the baselines on the first 100 (zero-shot, CPU), so the
baseline rows are the noisier ones: a percentage is good to about ±10
points with 100 images and ±6 with 250.

| Model | MathWriting | CROHME 2019 | CROHME 2023 | IM2LATEX-100K |
|---|---:|---:|---:|---:|
| [pix2tex](https://github.com/lukas-blecher/LaTeX-OCR) (zero-shot, n=100) | 0 / 0 | 0 / 0 | 0 / 0 | 49 / 51 |
| [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) (zero-shot, n=100) | 32 / 32 | 53 / 55 | 55 / 55 | 52 / 54 |
| Fine-tuned, step 1,236 of 4,000 (n=250) | 34.8 / 34.8 | 63.6 / 64.4 | 59.2 / 59.2 | 73.2 / 75.6 |
| **Fine-tuned v1, step 4,000 (n=250)** | **44.4 / 44.4** | **64.8 / 66.0** | **62.0 / 62.0** | **78.0 / 81.2** |

**Fine-tuned v2, Qwen3-VL-4B step 4,000 (full test set, n=17,930).**
Normalized exact match after `mathocr.postprocess.repair()`, scored on
`main` @ `607f371` with `scripts/pilot_gate.py`. Source:
[`results/v2_step4000_metrics.json`](results/v2_step4000_metrics.json).

| Test set | n | Norm. EM | ≤1 tok | ≤2 tok | CER | Token ER | BLEU-4 | Compile raw | Compile repaired |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MathWriting | 7644 | 63.46% (4851/7644) | 78.19% | 85.75% | 0.0789 | 5.84% | 90.94 | 99.83% (7631/7644) | 99.83% (7631/7644) |
| CROHME 2019 | 1199 | 79.98% (959/1199) | 88.16% | 92.74% | 0.0351 | 3.39% | 94.71 | 99.83% (1197/1199) | 99.83% (1197/1199) |
| CROHME 2023 | 2300 | 72.17% (1660/2300) | 83.09% | 89.00% | 0.0528 | 5.60% | 92.50 | 99.91% (2298/2300) | 99.91% (2298/2300) |
| IM2LATEX-100K | 6787 | 79.65% (5406/6787) | 83.39% | 89.41% | 0.0286 | 2.31% | 97.13 | **98.28%** (6670/6787) | **99.38%** (6745/6787) |

All four v2 benchmarks compile above 99% after `mathocr.postprocess.repair()`.
On IM2LATEX-100K, raw compile is 98.28% and repaired compile is 99.38%
(75 fixed, 0 regressions). IM2LATEX normalized exact match is 79.65% after
repair; the raw scores are 79.28% (5381/6787, pre-PR#21 normalizer) and
79.00% (5362/6787, `607f371` normalizer).

MathWriting and CROHME are handwritten; IM2LATEX-100K is printed. pix2tex
was trained on printed formulas only, so its zeros on the handwritten sets
are expected, and IM2LATEX (78.0 against 49.0 on the v1 n=250 slice) is the
fair head-to-head for that earlier table. Character error rate for v1 is
0.142 on MathWriting, 0.070 on CROHME 2019, 0.083 on CROHME 2023 and 0.023
on IM2LATEX. About 95% of v1 raw outputs compile on MathWriting and
IM2LATEX (99.6–100% on CROHME); most of the rest spell an environment name
letter by letter (`\begin { m a t r i x }`), which `mathocr/postprocess.py`
repairs and render match already applies.

Full v2 metrics: [`results/v2_step4000_metrics.json`](results/v2_step4000_metrics.json).
v1 metrics: [`results/finetuned_final/metrics.json`](results/finetuned_final/metrics.json);
baselines: [`results/baselines.json`](results/baselines.json). Reproduce
the baselines with `bash run_baseline.sh` after the quickstart.

The v2 model is an Unsloth QLoRA adapter (`r=32`) on
[Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)
(step 4,000), published as
[`linzialessandro/qwen3-vl-math-ocr`](https://huggingface.co/linzialessandro/qwen3-vl-math-ocr)
(commit `2b0cfd1007467990031f1cbdefb90cdd57dcec76`) with Q4_K_M and Q8_0
GGUF builds in
[`linzialessandro/qwen3-vl-math-ocr-GGUF`](https://huggingface.co/linzialessandro/qwen3-vl-math-ocr-GGUF)
(commit `94f3dab68203e8381c290ea54466d9cefd97ed1b`, CC BY-NC-SA 4.0) and an
interactive demo notebook on Google Colab:
[`notebooks/demo.ipynb`](https://colab.research.google.com/github/linzialessandro/qwen3-vl-math-ocr/blob/main/notebooks/demo.ipynb).

The v1 model is a LoRA adapter on Qwen3-VL-2B-Instruct (4,000 steps at
batch size 16, about one pass over the 63.7k-example mix). Its n=250 scores
are kept in the table above for historical comparison.

### Published artifacts (SHA-256)

Remote LFS SHA-256 values, recorded in
[`results/v2_step4000_metrics.json`](results/v2_step4000_metrics.json):

| File | Size | SHA-256 |
|---|---|---|
| [`adapter_model.safetensors`](https://huggingface.co/linzialessandro/qwen3-vl-math-ocr/blob/2b0cfd1007467990031f1cbdefb90cdd57dcec76/adapter_model.safetensors) | 315 MB | `27517840b7814cc74c34821cb7fa857754fb0c2620ed02037bde84a6a1f98486` |
| [`qwen3-vl-math-ocr-Q4_K_M.gguf`](https://huggingface.co/linzialessandro/qwen3-vl-math-ocr-GGUF/blob/94f3dab68203e8381c290ea54466d9cefd97ed1b/qwen3-vl-math-ocr-Q4_K_M.gguf) | 2.4G | `da4fc94d09c66dac9a0a04e758a6d659212126f2ad81f1127eef977c5e2a3699` |
| [`qwen3-vl-math-ocr-Q8_0.gguf`](https://huggingface.co/linzialessandro/qwen3-vl-math-ocr-GGUF/blob/94f3dab68203e8381c290ea54466d9cefd97ed1b/qwen3-vl-math-ocr-Q8_0.gguf) | 4.0G | `d6139a76ed07da5e920320f1760210860507b401df6a9cfe7148f971f1cb851e` |
| [`qwen3-vl-math-ocr-mmproj-f16.gguf`](https://huggingface.co/linzialessandro/qwen3-vl-math-ocr-GGUF/blob/94f3dab68203e8381c290ea54466d9cefd97ed1b/qwen3-vl-math-ocr-mmproj-f16.gguf) | 798M | `983947aabe5b6afe76b60b2ab95a5f605f5a61263b1f294ccce1b5ffddb2d29c` |

### Local GGUF (`llama-mtmd-cli`)

Download the language GGUF and the vision projector from the GGUF repo,
then run with the prompt from [`mathocr/prompt.py`](mathocr/prompt.py):

```bash
llama-mtmd-cli \
  -m qwen3-vl-math-ocr-Q4_K_M.gguf \
  --mmproj qwen3-vl-math-ocr-mmproj-f16.gguf \
  -c 4096 \
  --image-max-tokens 1024 \
  --image formula.png \
  --temp 0 \
  -p 'Transcribe the mathematical formula in this image into LaTeX. Output only the LaTeX code, without $ signs or any explanation.'
```

Apply `mathocr.postprocess.repair()` to the output before compiling.
See [docs/gguf.md](docs/gguf.md) for export and LM Studio notes.

## Quickstart (CPU)

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-cpu.txt
pytest -q
# 100 test images per source (a few MB; CROHME is read from Zenodo by HTTP range)
python scripts/prepare_data.py --out data/sample --limit 100 --splits test
python scripts/predict.py --data data/sample --out results/zero_shot_qwen3vl2b_cpu --limit 100 --batch-size 4
python scripts/evaluate.py results/zero_shot_qwen3vl2b_cpu
```

The prepared 105k-example set is also on the Hub, so you can skip the
source downloads:

```bash
python scripts/hub_data.py pull --dir data/full --repo linzialessandro/math-ocr-data --only im2latex_test
```

## How it works

- **Model.** [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)
  (4.4B, Apache-2.0), fine-tuned with Unsloth QLoRA (`r=32`, step 4,000).
  The merged model is exported to GGUF (Q4_K_M, Q8_0) plus the vision
  projector for llama.cpp and LM Studio (`scripts/export_gguf.py`).
- **Data.** 63,700 training images from MathWriting, CROHME, and
  IM2LATEX-100K, plus 23,448 val and 17,930 test. Prepared by
  `scripts/prepare_data.py`, hosted at
  [linzialessandro/math-ocr-data](https://huggingface.co/datasets/linzialessandro/math-ocr-data).
  HME100K is left out (no license, and it is children's handwriting).
  Train rows whose normalized formula appears in any test set are dropped;
  train/test overlap is 0.
- **Normalization.** The three sources write LaTeX differently. Before
  scoring, [mathocr/normalize.py](mathocr/normalize.py) strips what a pen
  cannot show (spacing, `\left`/`\right`, font wrappers) and canonicalizes
  synonyms, so a correct answer in any house style counts. Training targets
  use that form. `mathocr.postprocess.repair()` restores compile-ready
  environment names and font groups.
- **Compute.** Fine-tuning is budgeted at about **20 Google Colab compute
  units** (a T4 or L4), enough for one epoch on the 63,700-example mix.
  Data prep and packing run on CPU, not on a GPU. Session plans are in
  [docs/gpu-plan.md](docs/gpu-plan.md) (including the [v2 4B QLoRA pilot](docs/gpu-plan.md#v2-pilot),
  capped at 7.0 CU with a session-3 MathWriting n=100 early-stop check).

## Roadmap

Fairer eval (a render check, not only exact match), a public leaderboard,
full lines and pages, and a Mac GGUF / HF Space demo: see
[docs/roadmap.md](docs/roadmap.md).

## Limitations

- v2 scores are on the full public test splits (17,930 images). The v1
  and zero-shot rows above use smaller slices (250 and 100 images).
- The handwriting data is digital ink or paper scans, not phone photos of
  notebooks. A model trained here may do worse on camera photos.
- Exact match is strict. Two strings that render the same formula can still
  score as wrong; a render-check metric is on the roadmap.
- A published model trained on this data is **CC BY-NC-SA 4.0**
  (non-commercial). The code stays MIT. The Qwen3-VL-4B-Instruct base
  weights are Apache-2.0.

## License

- **Code:** MIT ([LICENSE](LICENSE)). This repository does not ship the
  images.
- **Base model:** [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)
  is [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0).
- **Data and any model trained on it:** [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/),
  because MathWriting is CC BY-NC-SA 4.0 and CROHME is CC BY-NC-SA 3.0.
  IM2LATEX-100K is CC0; the combination follows the stricter license.
  Details in [docs/datasets.md](docs/datasets.md).

## Citation

If you use the code or the prepared dataset, please cite the original
sources (and this repository if useful):

```bibtex
@misc{linzi2026mllearning,
  title        = {qwen3-vl-math-ocr: handwritten math to LaTeX},
  author       = {Linzi, Alessandro},
  year         = {2026},
  howpublished = {\url{https://github.com/linzialessandro/qwen3-vl-math-ocr}}
}

@inproceedings{gervais2025mathwriting,
  title     = {MathWriting: A Dataset For Handwritten Mathematical Expression Recognition},
  author    = {Gervais, Philippe and Fadeeva, Anastasiia and Maksai, Andrii},
  booktitle = {Proceedings of the 31st ACM SIGKDD Conference on Knowledge Discovery and Data Mining},
  year      = {2025},
  note      = {arXiv:2404.10690}
}

@dataset{xie2023crohme,
  title     = {ICDAR 2023 CROHME: Competition on Recognition of Handwritten Mathematical Expressions},
  author    = {Xie, Yejing and Mouch{\`e}re, Harold and Simistira Liwicki, Foteini and Rakesh, Sumit and Saini, Rajkumar and Nakagawa, Masaki and Nguyen, Cuong Tuan and Truong, Thanh-Nghia},
  year      = {2023},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.8428035}
}

@inproceedings{deng2017image,
  title     = {Image-to-Markup Generation with Coarse-to-Fine Attention},
  author    = {Deng, Yuntian and Kanervisto, Anssi and Ling, Jeffrey and Rush, Alexander M.},
  booktitle = {Proceedings of the 34th International Conference on Machine Learning},
  year      = {2017}
}
```

## Acknowledgements

MathWriting (Google Research), the CROHME organizers and contributors, and
the IM2LATEX-100K authors. The base model is Qwen3-VL-4B-Instruct (Qwen
team, Apache-2.0). Training runs on Google Colab. pix2tex (Blecher) is the
printed-formula baseline; TexTeller is planned for the GPU eval.
