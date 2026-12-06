---
license: cc-by-nc-sa-4.0
task_categories:
  - image-to-text
tags:
  - handwriting
  - math
  - latex
  - ocr
  - mathwriting
  - crohme
  - im2latex
pretty_name: math-ocr-data (handwritten and printed math to LaTeX)
size_categories:
  - 100K<n<1M
viewer: false
---

# math-ocr-data

Images of mathematical formulas paired with LaTeX, prepared for fine-tuning a
vision-language model to transcribe handwritten and printed math. It is the
training and evaluation data of the
[qwen3-vl-math-ocr](https://github.com/linzialessandro/qwen3-vl-math-ocr) project, and
the files are exactly what its `scripts/prepare_data.py` produces.

**Overall license: CC BY-NC-SA 4.0** (non-commercial, attribution,
share-alike). It is the strictest of the three source licenses below, so it
governs the combination. Models trained on this data should keep the same
terms.

## Sources and licenses

| Source | What | License | Original |
|---|---|---|---|
| MathWriting (Google) | handwritten formulas (digital pen / touch), rendered to images | CC BY-NC-SA 4.0 | [paper](https://arxiv.org/abs/2404.10690), [code and data](https://github.com/google-research/google-research/tree/master/mathwriting); images loaded from the rendered mirror [deepcopy/MathWriting-human](https://huggingface.co/datasets/deepcopy/MathWriting-human) |
| CROHME 2011-2019 / 2023 | handwritten formulas, scans and rendered ink | CC BY-NC-SA 3.0 | [Zenodo 8428035](https://zenodo.org/records/8428035), [TC11 page](https://tc11.cvc.uab.es/datasets/ICDAR2019-CROHME-TDF_1) |
| IM2LATEX-100K | printed formulas rendered from arXiv LaTeX | CC0 1.0 | [Zenodo 56198](https://zenodo.org/records/56198), [HF export](https://huggingface.co/datasets/yuntian-deng/im2latex-100k) |

Each original keeps its own license for its own part. The combination is
offered under CC BY-NC-SA 4.0 as the conservative choice (all three
sources allow non-commercial, attributed, share-alike use). This is not
legal advice; if you need the parts separately, filter by the `source`
field and check each original.

## Contents

One tar per `<source>_<split>`, each holding `<source>_<split>.jsonl` and an
`images/<source>/<split>/*.png` folder. `inventory.json` lists the tars with
size and sha256; `stats.json` has the preparation counts.

Each JSONL line:

```json
{"id": "mathwriting-test-00ba90fe7f71d8c6", "source": "mathwriting",
 "split": "test", "image": "images/mathwriting/test/....png",
 "latex": "<label as in the source>", "latex_norm": "<normalized label>"}
```

`latex_norm` is the label after the project's normalizer
(`mathocr/normalize.py`: no delimiters or spacing commands, `\left`/`\right`
and font wrappers dropped, synonyms merged, scripts always braced, one
space between tokens). Training targets and all metrics use it.

### Splits and counts

| Source | train | val | test |
|---|---:|---:|---:|
| MathWriting | 36,000 | 15,674 | 7,644 |
| CROHME 2019 (incl. 2023 train forms) | 11,700 | 1,702 | 1,199 |
| CROHME 2023 test | | | 2,300 |
| IM2LATEX-100K | 16,000 | 6,072 | 6,787 |
| **Total** | **63,700** | **23,448** | **17,930** |

- Test and val are each source's official splits (MathWriting `test`/`val`;
  CROHME 2019 test, 2023 test, and 2016 test + 2023 val as validation;
  IM2LATEX `test`/`val`).
- Train is a subset: MathWriting and IM2LATEX train are capped (36,000 and
  16,000 of 229,864 and 55,033); CROHME train is the full 2019 and 2023
  train forms.
- Labels longer than 200 normalized tokens and empty labels were dropped
  (1 and 22 in IM2LATEX test, 1 in CROHME train).

### Overlap filtering

A training record is dropped if its normalized formula occurs in **any** test
manifest, even if written by a different hand or from a different source
(MathWriting 597, CROHME 323, IM2LATEX 56 records). Train/test formula overlap
is 0 (checked by `scripts/verify_data.py`). Train and val are not
filtered against each other.

### Processing

- MathWriting images are the mirror's renderings of the online ink
  (max 512 px, with mild stroke-width and colour jitter applied by the
  mirror), not the original InkML.
- CROHME images come from the 2023 package's PNGs. Strokes are one pixel
  wide on a large canvas, so they were thickened, cropped to the ink and
  padded. Labels are the InkML `truth` LaTeX annotation.
- Only the image and the LaTeX label were kept. CROHME InkML files also
  carry **writer metadata** (age, gender, handedness, writer id); it was
  **not read or stored**. The original image filenames embed the source's
  own pseudonymous session ids (for example `ISICal19_1201_em_750`), which
  appear in the `id` field.
- No personal data was added. The dataset contains no text other than LaTeX
  formulas.

## Intended use and limits

For non-commercial research and learning. The handwriting sets are
pen/touch captures or scans by adult volunteers and competition participants;
there are no camera photos of paper, so models trained here may do worse on
phone photos.

## Citations

```bibtex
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

Please cite the original sources when you use this data.
