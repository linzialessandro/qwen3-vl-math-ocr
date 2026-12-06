# v1 Math-OCR Evaluation Error Clusters

- **Total evaluated samples**: 1000
- **Total failures** (`normalize(ref) != normalize(hyp)`): 377
- **Compile check method**: `pdflatex`
- **Step 2 Gemini labelling**: model=`gemini-4-hydrogen`, residual=18, labelled=0, actual spend=`$0.000000` (cap `$1.00`) — skipped (GEMINI_API_KEY not set)

## Ordered Deterministic Rule Precedence

Each failure is assigned **one primary cluster** by the first matching rule below (all matching conditions are also recorded in `secondary_tags`):

1. **`non_compiling`** — Hypothesis fails pdflatex compilation (or brace/environment balance fallback when pdflatex is unavailable), including spaced environment names.
2. **`normalization_only`** — Equal after looser normalization (recursive arg bracing, bare-brace cleanup, spelled-out operator names like sin/\sin, '/\prime, \cdot\cdot\cdot/\ldots, ||/\|, sub/sup order, trailing punctuation) or after postprocess.repair.
3. **`truncation_or_runaway`** — Hypothesis is empty, severely truncated (<=40% of ref length for len(ref)>=6 or prefix missing >=3 tokens), runaway (>=max(2*len(ref)+6, 20) or >=256 tokens), or has a repeated n-gram loop absent in ref.
4. **`case_or_script`** — All token edits are pure substitutions of ASCII case pairs (e.g. C/c, K/k) or lookalike glyph pairs (1/l/I/|, 0/O/o), with no structural tokens changed.
5. **`symbol_confusion`** — No structural tokens changed, and either token-level edit distance is 1-2 or all edits are substitutions over at most 2 distinct single-symbol confusion pairs.
6. **`structure`** — Structural token sequence differs (^, _, braces, \frac, \sqrt, matrices, big operators, accents, brackets), a structural token is edited, or tokens move across brace-group depth.
7. **`other_unlabelled`** — Residual multi-error or complex mismatches not captured by the deterministic rules above.

## Cluster Counts by Test Set

| Cluster | crohme2019 | crohme2023 | im2latex | mathwriting | Overall | % of Failures |
|---|---:|---:|---:|---:|---:|---:|
| `non_compiling` | 1 (1.1%) | 0 (0.0%) | 4 (7.3%) | 7 (5.0%) | **12** | 3.2% |
| `normalization_only` | 10 (11.4%) | 9 (9.5%) | 10 (18.2%) | 1 (0.7%) | **30** | 8.0% |
| `truncation_or_runaway` | 0 (0.0%) | 1 (1.1%) | 0 (0.0%) | 0 (0.0%) | **1** | 0.3% |
| `case_or_script` | 4 (4.5%) | 5 (5.3%) | 1 (1.8%) | 11 (7.9%) | **21** | 5.6% |
| `symbol_confusion` | 45 (51.1%) | 52 (54.7%) | 12 (21.8%) | 55 (39.6%) | **164** | 43.5% |
| `structure` | 26 (29.5%) | 20 (21.1%) | 25 (45.5%) | 60 (43.2%) | **131** | 34.7% |
| `other_unlabelled` | 2 (2.3%) | 8 (8.4%) | 3 (5.5%) | 5 (3.6%) | **18** | 4.8% |
| **Total** | 88 | 95 | 55 | 139 | **377** | 100.0% |

## Top Symbol & Case Confusion Pairs

| Rank | Reference token | Predicted token | Count |
|---:|---|---|---:|
| 1 | `\vartheta` | `v` | 8 |
| 2 | `r` | `n` | 6 |
| 3 | `s` | `S` | 6 |
| 4 | `w` | `\omega` | 5 |
| 5 | `C` | `c` | 4 |
| 6 | `b` | `6` | 4 |
| 7 | `r` | `x` | 4 |
| 8 | `n` | `x` | 4 |
| 9 | `.` | `,` | 4 |
| 10 | `\rho` | `p` | 4 |
| 11 | `\pi` | `x` | 3 |
| 12 | `9` | `q` | 3 |
| 13 | `n` | `m` | 3 |
| 14 | `x` | `\lambda` | 3 |
| 15 | `X` | `x` | 3 |

## Examples per Cluster (up to 3)

### `non_compiling` (12)
- **`crohme2019-test-ISICal19_1210_em_873`** (crohme2019)
  - ref: `$3^7 c^5+3^6 c^4-2754 c^3-702 c^2+711 c+85$`
  - hyp: `3 ^ { 7 } ^ { 5 } + 3 ^ { 6 } ^ { 4 } - 2 7 5 4 3 - 7 0 2 c ^ { 2 } + 7 1 1 c + 8 5`
- **`im2latex-test-7e1098abc4`** (im2latex)
  - ref: `V _ { a b \ \ m n } ^ { k } = \frac { 1 } { g } \ E _ { a } ^ { r } \ E _ { b } ^ { s } \epsilon _ { r s ( m } \ \delta _ { n ) } ^ { i } .`
  - hyp: `V _ { a b } ^ { k } _ { m n } = \frac { 1 } { g } E _ { a } ^ { r } E _ { b } ^ { s } \epsilon _ { r s ( m } \delta _ { n ) } ^ { i } .`
- **`im2latex-test-4d73f273d6`** (im2latex)
  - ref: `{ \cal T } = \left( \begin{array} { l l } { e ^ { i ( \theta _ { 1 } + \theta _ { 2 } ) } } & { 0 } \\ { 0 } & { e ^ { - i ( \theta _ { 1 } + \theta _ { 2 } ) } } \\ \end{array} \right) \quad .`
  - hyp: `\mathcal { T } = ( \begin { a r r a y } { c c } { e ^ { i ( \theta _ { 1 } + \theta _ { 2 } ) } } & 0 \\ 0 & e ^ { - i ( \theta _ { 1 } + \theta _ { 2 } ) } \\ \end { a r r a y } ) .`

### `normalization_only` (30)
- **`crohme2019-test-ISICal19_1202_em_769`** (crohme2019)
  - ref: `$\sqrt {-g} =r^2\sin\theta$`
  - hyp: `\sqrt { - g } = r ^ { 2 } s i n \theta`
- **`crohme2019-test-ISICal19_1202_em_773`** (crohme2019)
  - ref: `$C=-m\cos a$`
  - hyp: `C = - m c o s a`
- **`crohme2019-test-ISICal19_1203_em_784`** (crohme2019)
  - ref: `$f \rightarrow \cos^2 {t} - \cos^2 {\theta}$`
  - hyp: `f \rightarrow \cos ^ { 2 } t - \cos ^ { 2 } \theta`

### `truncation_or_runaway` (1)
- **`crohme2023-test-form_239_E1909`** (crohme2023)
  - ref: `\frac{1}{x^{2}}`
  - hyp: `.`

### `case_or_script` (21)
- **`crohme2019-test-ISICal19_1202_em_771`** (crohme2019)
  - ref: `$C \leq 7 \times 10^{-7}$`
  - hyp: `c \leq 7 \times 1 0 ^ { - 7 }`
- **`crohme2019-test-UN19_1004_em_50`** (crohme2019)
  - ref: `$z = \frac{-b}{a}$`
  - hyp: `Z = \frac { - b } { a }`
- **`crohme2019-test-UN19_1006_em_83`** (crohme2019)
  - ref: `$\lim_{L\rightarrow \infty }a_{\pi}L^2$`
  - hyp: `\lim _ { l \rightarrow \infty } a _ { \pi } l ^ { 2 }`

### `symbol_confusion` (164)
- **`crohme2019-test-ISICal19_1203_em_785`** (crohme2019)
  - ref: `$2\pi -\frac{2\pi}{3} =\frac{4\pi}{3}$`
  - hyp: `2 x - \frac { 2 x } { 3 } = \frac { 4 x } { 3 }`
- **`crohme2019-test-ISICal19_1203_em_788`** (crohme2019)
  - ref: `$x + (y \div 7) = 7b$`
  - hyp: `x + ( y \div 7 ) = 7 6`
- **`crohme2019-test-ISICal19_1203_em_793`** (crohme2019)
  - ref: `$A_{oo}$`
  - hyp: `A _ { 0 }`

### `structure` (131)
- **`crohme2019-test-ISICal19_1201_em_762`** (crohme2019)
  - ref: `$\frac{\sqrt[3]{7}}{4}$`
  - hyp: `\frac { 2 \sqrt { 7 } } { 4 }`
- **`crohme2019-test-ISICal19_1203_em_791`** (crohme2019)
  - ref: `$\sin k_nx^5$`
  - hyp: `\sin k n x ^ { 5 }`
- **`crohme2019-test-ISICal19_1204_em_796`** (crohme2019)
  - ref: `$F_{[p+2]}^2=F_{[p+2]\alpha _{1}\ldots \alpha _{p+2}}F_{[p+2] }^{\alpha _{1}\ldots \alpha _{p+2}}$`
  - hyp: `F _ { [ p + 2 ] } ^ { 2 } = F _ { [ p + 2 ] } \alpha _ { 1 } \ldots \alpha _ { p + 2 } F _ { [ p + 2 ] } ^ { \alpha _ { 1 } \ldots \alpha _ { p + 2 } }`

### `other_unlabelled` (18)
- **`crohme2019-test-ISICal19_1204_em_809`** (crohme2019)
  - ref: `$V_2(x) = \frac{1}{\sin^2 (x)}$`
  - hyp: `v _ { 2 } ( x ) = \frac { 1 } { s i n ^ { 2 } ( x ) }`
- **`crohme2019-test-ISICal19_1205_em_817`** (crohme2019)
  - ref: `$C=\frac{1}{32}+\frac{\log{2}}{96}$`
  - hyp: `c = \frac { 1 } { 3 2 } + \frac { l o g 2 } { 9 6 }`
- **`crohme2023-test-form_066_E525`** (crohme2023)
  - ref: `\theta=2\alpha_1 + 4 \alpha_2 + 6\alpha_3 + 5\alpha 4 + 4_\alpha 6 + 2_\alpha 7 + 3\alpha_5`
  - hyp: `\theta = 7 \alpha _ { 1 } + 4 \alpha _ { 2 } + 6 \alpha _ { 3 } + 5 \alpha _ { 4 } + 4 \alpha _ { 6 } + 2 \alpha _ { 7 } + 8`

## Implied Data and Training Fixes

- **`symbol_confusion` (164) & `case_or_script` (21)** — Largest error share. Visually similar glyphs (`\vartheta`/`v`, `r`/`n`, `w`/`\omega`, `b`/`6`, `\rho`/`p`, `C`/`c`, `s`/`S`) indicate the frozen vision encoder lacks fine-grained stroke discrimination. **Fix**: unfreeze the vision tower (or top blocks / higher-rank LoRA on vision + projector), render/upscale crops at higher resolution, and oversample training examples containing top confusion pairs.
- **`structure` (131)** — Subscript/superscript placement, fraction/sqrt scope, and bracket mismatches dominate multi-token errors. **Fix**: add synthetic structural compositions (nested fractions, scripts on sums/integrals, matrices) and keep a balanced mix of MathWriting + CROHME + im2latex with consistent target normalization.
- **`normalization_only` (30)** — Pure convention mismatches (spelled-out operators `s i n`/`c o s`/`l o g` from MathWriting leaking into CROHME, unbraced `\sqrt 3` inside `\frac`, `'` vs `\prime`, `\cdot\cdot\cdot` vs `\ldots`, extra braces after `^{...}`, sub/sup ordering). **Fix**: update `mathocr/normalize.py` and re-normalize training targets so all datasets share one canonical operator/brace/prime representation before v2 fine-tuning.
- **`non_compiling` (12; 9 fixed by `postprocess.repair`)** — Most compile failures are spaced environment names (`\begin { m a t r i x }`) caused by token-spaced training targets; the rest are double scripts (`^ { 7 } ^ { 5 }`). **Fix**: keep environment names glued in training targets (or always apply `postprocess.repair` at inference) and consider lightweight grammar/brace-constrained decoding to block double scripts.
- **`truncation_or_runaway` (1)** — Nearly eliminated in v1 finetuned_final (only rare blank/dot collapses). Keep EOS/length monitoring in v2 eval.
- **Regression & property tests to add**:
  - `normalization_only` -> unit/property tests in `tests/test_normalize.py` for idempotence and canonicalization of nested `\sqrt`, operator names, primes, and sub/sup order.
  - `non_compiling` -> regression tests for `postprocess.repair` on spaced environments and brace/double-script checks in `tests/test_error_clusters.py`.
  - `truncation_or_runaway`, `case_or_script`, `symbol_confusion`, `structure` -> deterministic rule tests + budget cap / dry-run / key non-leakage tests in `tests/test_error_clusters.py`.
