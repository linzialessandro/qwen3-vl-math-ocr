# qwen3-vl-math-ocr

A photo of handwritten math, back as LaTeX — a small open vision-language
model, trained on public data with free Colab compute.

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Dataset](https://img.shields.io/badge/Hugging%20Face-math--ocr--data-ffcc00?logo=huggingface&logoColor=white)](https://huggingface.co/datasets/linzialessandro/math-ocr-data)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/linzialessandro/qwen3-vl-math-ocr/blob/main/notebooks/demo.ipynb)

<p align="center">
  <img src="docs/assets/hero.png" alt="Six test formulas from the public dataset (MathWriting, CROHME 2023, IM2LATEX-100K) shown next to their gold LaTeX labels." width="100%">
</p>

<p align="center"><sub>Six held-out test images from <a href="https://huggingface.co/datasets/linzialessandro/math-ocr-data">linzialessandro/math-ocr-data</a>, with the gold LaTeX under each one. The strip is built by <code>scripts/make_hero.py</code>.</sub></p>

The training set, the code, and the model card are public. Every number below comes from a script in this repository.

## Results

Normalized exact match / render match (rendered images of reference and
prediction agree), %. The fine-tuned model is scored on the first 250 test
images per source; the baselines on the first 100 (zero-shot, CPU), so the
baseline rows are the noisier ones: a percentage is good to about ±10
points with 100 images and ±6 with 250.

| Model | MathWriting | CROHME 2019 | CROHME 2023 | IM2LATEX-100K |
|---|---:|---:|---:|---:|
| [pix2tex](https://github.com/lukas-blecher/LaTeX-OCR) (zero-shot, n=100) | 0 / 0 | 0 / 0 | 0 / 0 | 49 / 51 |
| [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) (zero-shot, n=100) | 32 / 32 | 53 / 55 | 55 / 55 | 52 / 54 |
| Fine-tuned, step 1,236 of 4,000 (n=250) | 34.8 / 34.8 | 63.6 / 64.4 | 59.2 / 59.2 | 73.2 / 75.6 |
| **Fine-tuned v1, step 4,000 (n=250)** | **44.4 / 44.4** | **64.8 / 66.0** | **62.0 / 62.0** | **78.0 / 81.2** |

MathWriting and CROHME are handwritten; IM2LATEX-100K is printed. pix2tex
was trained on printed formulas only, so its zeros on the handwritten sets
are expected, and IM2LATEX (78.0 against 49.0) is the fair head-to-head.
Character error rate for v1 is 0.142 on MathWriting, 0.070 on CROHME 2019,
0.083 on CROHME 2023 and 0.023 on IM2LATEX. About 95% of raw outputs
compile on MathWriting and IM2LATEX (99.6–100% on CROHME); most of the rest
spell an environment name letter by letter (`\begin { m a t r i x }`),
which `mathocr/postprocess.py` repairs and render match already applies.
Full metrics: [`results/finetuned_final/metrics.json`](results/finetuned_final/metrics.json);
baselines: [`results/baselines.json`](results/baselines.json). Reproduce
the baselines with `bash run_baseline.sh` after the quickstart.

The v1 model is a LoRA adapter on Qwen3-VL-2B-Instruct (4,000 steps at
batch size 16, about one pass over the 63.7k-example mix), published as
[`linzialessandro/qwen3-vl-math-ocr`](https://huggingface.co/linzialessandro/qwen3-vl-math-ocr)
with Q4_K_M and Q8_0 GGUF builds in
[`linzialessandro/qwen3-vl-math-ocr-GGUF`](https://huggingface.co/linzialessandro/qwen3-vl-math-ocr-GGUF)
(CC BY-NC-SA 4.0) and an interactive demo notebook on Google Colab:
[`notebooks/demo.ipynb`](https://colab.research.google.com/github/linzialessandro/qwen3-vl-math-ocr/blob/main/notebooks/demo.ipynb).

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

- **Model.** [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct)
  (2.1B, Apache-2.0), fine-tuned with LoRA (Unsloth on Colab). The merged model is exported to GGUF
  (Q4_K_M, Q8_0) plus the vision projector for llama.cpp and LM Studio
  (`scripts/export_gguf.py`).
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
  use that form.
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

- The published scores are **zero-shot**, on 100 images per source
  (±10 points). There is no fine-tuned number in this README yet.
- The handwriting data is digital ink or paper scans, not phone photos of
  notebooks. A model trained here may do worse on camera photos.
- Exact match is strict. Two strings that render the same formula can still
  score as wrong; a render-check metric is on the roadmap.
- A published model trained on this data will be **CC BY-NC-SA 4.0**
  (non-commercial). The code stays MIT.

## License

- **Code:** MIT ([LICENSE](LICENSE)). This repository does not ship the
  images.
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
the IM2LATEX-100K authors. The base model is Qwen3-VL-2B-Instruct (Qwen
team, Apache-2.0). Training runs on Google Colab. pix2tex (Blecher) is the
printed-formula baseline; TexTeller is planned for the GPU eval.
