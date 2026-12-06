# Colab GPU plan (v1)

Session 1 has been run on an L4 (2026-12-05); its figures are marked
*measured* in the session 1 section. Other GPU figures are estimates,
to be replaced as later sessions are measured. Sequence lengths and the
zero-shot baseline were measured on CPU in this repository.

**Plan B (tokenless) is the current plan.** The L4 refused
`create_runtime` twice on 2026-12-05 earlier in the day (it worked at 14:58),
and no Hugging Face token goes onto the runtime. So: data comes from the public dataset repo, checkpoints
stay on the runtime and are copied to a local machine
([Tokenless flow](#tokenless-flow)), and the GPU is a T4 unless an L4 turns
up. The L4 tables below are kept for that case.

## Inputs

| Item | Value |
|---|---|
| Base model | `Qwen/Qwen3-VL-2B-Instruct` (2.13B params, Apache-2.0); Unsloth mirror `unsloth/Qwen3-VL-2B-Instruct` |
| Method | LoRA r=16 on the language model's attention + MLP projections, bf16 weights on L4, fp16 on T4 (`--precision auto` picks by compute capability; a T4 has no native bf16). 2B in fp16 is ~4.3 GB, so no 4-bit is needed on either card |
| Training data | ~64k-example mix: MathWriting 36k, CROHME ~12k, IM2LATEX 16k, from the public [`linzialessandro/math-ocr-data`](https://huggingface.co/datasets/linzialessandro/math-ocr-data) ([datasets.md](datasets.md)) |
| Steps | L4: 4,000 × batch 16 (8 × 2) = 64k examples. T4: 3,000 × 16 = 48k examples (0.75 epoch of the 64k mix; the cosine schedule is set by `--max-steps`, which must stay constant across sessions) |
| Sequence length | *measured* on 100 test images per source with the real processor: mean 134 (MathWriting), 243 (CROHME 2019), 165 (CROHME 2023), 160 (im2latex) tokens including image tokens; answers 20–52 tokens |
| GPU | L4 24 GB (Colab rate read on 2026-12-02: **2.33 CU/h**). T4 fallback at a planning rate of 1.5 CU/h |

## Throughput estimate

Anchors from this account's earlier Colab runs (Qwen3-4B text QLoRA with
Unsloth, batch 8, about 650 tokens per example):

| Run | GPU | s/step | tokens/s |
|---|---|---:|---:|
| 2026-11-24 writing run | L4 | 2.0 (206 steps in 413 s) | ~2,600 |
| 2026-11-28 LaTeX run | T4 | 9.9 (352 steps in 3,499 s) | ~490 |

Scaled to 2.1B parameters (×1.9) that is ~5,000 tokens/s on L4 and ~900 on
T4. An example here is ~170 tokens (*measured*, above), ~220 with padding,
so the naive figure is ~22 examples/s on L4. Short sequences, the vision
tower and image decoding in the data loader all cost extra, so the plan
assumes **8 examples/s on L4** and **2 examples/s on T4**, about a third of
the naive figure.

| | L4 (8 ex/s) | T4 (2 ex/s) |
|---|---:|---:|
| 4,000 steps (64k examples) | ~2.2 h | ~8.9 h |
| CU for training | ~5.2 | ~13.3 |

The L4 is about 2.5× cheaper per example than the T4, so the plan uses the
L4. The L4 has also refused `create_runtime` with FAILED_PRECONDITION on 4
of the last 6 attempts on this account (24–29 Nov 2026); then the
plan falls back to the T4 at the rates and session caps below.

## Session 1 results (2026-12-05, L4, measured)

The L4 was available this time, so session 1 ran on it (plan B, tokenless).

| Item | Measured |
|---|---|
| Runtime | L4 23 GB, bf16 (compute capability 8.9), created on the first try |
| Wall / CU | 35 min 55 s = 1.39 CU at 2.33 CU/h (cap 1.5) |
| Setup | `pip install` ~1 min (Colab image has most of it), anonymous data pull 22 s (1.9 GB), model load ~1 min |
| Smoke (30 steps) | loss 1.12 → 0.24, eval loss 0.186, peak 14.8 GB |
| Training | 1,236 of 4,000 steps (batch 8 × 2), **1.06 s/step = ~15 examples/s** (the plan assumed 8), peak 15.9 GB |
| Loss | train 1.12 (step 10), ~0.11 (step 200), ~0.09 (step 600), ~0.08 (step 1,230); eval 0.101 (step 500), 0.092 (step 1,000) |
| Checkpoint | `checkpoint-1236` + adapter, 290,918,400 B, sha256 `5ed4ac34…86cf` (0.29 GB; 200 MB per checkpoint, 70 MB adapter) |
| Transfer | download 24 s (11.5 MiB/s, 6 × 8 MiB in parallel); upload of a 24 MB test file 3.4 MiB/s with only 3 parts |

Fine-tuned adapter at step 1,236, first 250 test images per source (the
zero-shot rows are the first 100, so the two are comparable only roughly):

| Test set | exact | CER | BLEU-4 | compile | zero-shot exact / CER |
|---|---:|---:|---:|---:|---|
| MathWriting | 34.8% | 0.170 | 80.6 | 96.4% | 32% / 0.392 |
| CROHME 2019 | 63.6% | 0.096 | 86.7 | 99.2% | 53% / 0.164 |
| CROHME 2023 | 59.2% | 0.075 | 89.0 | 99.6% | 55% / 0.153 |
| IM2LATEX | 73.2% | 0.077 | 95.5 | 95.2% | 52% / 0.081 |

(`results/finetuned_step1236_l4/metrics.json`; prediction files are not
committed.) Compile rate, computed locally, dropped slightly on IM2LATEX and
MathWriting; after the fine-tune it is worth reading those failures.

**Revised plan for the rest, on an L4:** 2,764 steps remain at ~1.06 s/step,
about 49 minutes of training. One session would pass the ~1 h login window,
so two sessions of ~1,400 steps each: ~25 min training + ~6 min setup and
transfer = ~32 min ≈ 1.25 CU each, **~2.5 CU**; then eval with the final
adapter (250 images per source took ~4 min) and the GGUF/merge export ≈ 0.4
CU. **Math-OCR total ≈ 4.3 CU of the 20 CU cap.** If only a T4 is available
the earlier T4 plan applies, with `--max-steps` unchanged at 4,000.

## Session plan (T4, tokenless)

The Colab MCP login and the runtime proxy token each last about an hour, so
a session is kept under 50 minutes and ends with `delete_runtime`. Training
runs in the background in the runtime (`nohup`), stops itself at
`--deadline-ts` after saving, and checkpoints every 100 steps.

Per session on a T4 (estimates until session 1 measures them):

| Step | Minutes |
|---|---:|
| create runtime, `pip install` (Unsloth stack), clone | ~6 |
| pull the 6 training tars anonymously (1.9 GB) and the model (4.3 GB) | ~5 |
| upload the previous checkpoint from a local machine and unpack (~0.25 GB) | ~2 |
| train to the deadline | ~34 |
| pack + download the new checkpoint, `delete_runtime` | ~3 |
| **Wall** | **~50** |

At 2 ex/s the training window is ~4,100 examples, about **260 steps of 16**
per session, so 3,000 steps take about **12 sessions**. That is 12 × 50 min
× 1.5 CU/h ≈ **15 CU**, plus ~1 CU for the final eval and adapter export
(one session of ~40 min): **~16 CU, inside the approved 20 CU cap**, and
the project total stays under 24 CU of the 60 CU ceiling (6.8 CU used so
far). Each session stays inside the cap listed in the table below.

| # | GPU | What | Wall | Est. CU | Cap |
|---|---|---|---:|---:|---:|
| 0 | none (local CPU) | data prep, push to the Hub. **Done, 0 CU** | | 0 | |
| 1 | T4 | install, **30-step smoke** (s/step, VRAM, loss finite in fp16), then train to the deadline | 50 min | 1.25 | 1.5 |
| 2–12 | T4 | upload checkpoint, resume, train | 11 × 50 min | 13.8 | 1.5 each |
| 13 | T4 | eval on the test sets with the adapter; export the adapter | 40 min | 1.0 | 1.3 |
| | | **Total** | ~10.5 h GPU | **~16** | 20 |

Fewer sessions if the measured speed beats the guess; if it is slower
(1.5 ex/s), `--max-steps` drops to 2,200 rather than raising the cap. If an
L4 becomes available, the same flow runs at ~8 ex/s and 2.33 CU/h: ~3
sessions of 50 minutes, ~9 CU in total.

The first session's smoke test must show finite loss in fp16. If it NaNs,
the fallback is `--load-in-4bit` (QLoRA, fp16 compute) or the L4, decided
then. A kernel-side watchdog (`colab/watchdog.py`) unassigns the runtime
at the session cap; it is untested on an MCP-created runtime, and
`delete_runtime` stays the rule either way.

The project budget policy is to flag a session at 50% and 80% of its CU
cap, and the project as a whole if the total passes 45 CU.

## Tokenless flow

No secret goes onto the runtime.

1. **Data**: `colab/session.sh` pulls the needed tars from the public
   dataset repo, anonymously (`scripts/hub_data.py pull --only ...`), and
   the base model from the public Qwen repo.
2. **Checkpoints stay on the runtime** (`/content/ckpt`, newest two kept).
   `bash colab/session.sh pack` (and the runtime pack watcher) writes
   `/content/ckpt_pack/ckpt-step-<N>.tar` atomically (`*.part` then rename)
   plus `ckpt-step-<N>.json` `{name, step, tar, bytes, sha256}`, and a
   `ckpt.json` pointer to the latest pack. Older step-named tars are left
   in place so a later pack cannot overwrite a file being downloaded. The
   4B-pilot packed checkpoint is ~1.27 GB (adapter + optimizer).
3. **A local machine downloads it**: `scripts/colab_transfer.py download` and
   `watch` read only completed step-named tars over the runtime's HTTP
   interface (`GET {url}/files/...` with `Range`, 8 MiB chunks, a few in
   parallel, each retried), verifies the sha256, and stores the latest
   locally as `ckpt.tar`. The runtime URL and proxy token come from
   `get_runtime`, are passed in the environment (`COLAB_RUNTIME_URL`,
   `COLAB_PROXY_TOKEN`) and are never printed or committed.
4. **Next session** a local machine uploads that `ckpt.tar` in 8 MiB base64
   parts (`upload`, default 8 workers), then `bash colab/session.sh unpack`
   joins, verifies the sha256 and extracts to `/content/ckpt`, and `train`
   resumes from it.

Why not base64 through `execute_code`: it would put ~1.4× the file into the
conversation, i.e. ~100 MB of base64 (tens of millions of tokens) for a
70 MB file. The HTTP route moves the bytes outside the conversation. If the HTTP route is refused by the Colab proxy in practice, the fallback
is `gdown`/Drive, which is not part of the current flow.

Measured locally against a localhost mock of the Colab interface, fake 70 MiB
file (CPU only; this is chunk/base64/hash overhead, not the Colab
network): pack + sha256 0.2 s, download 0.12–0.16 s, upload 0.8–0.95 s
(base64 + JSON), unpack + verify 0.2 s, for chunk sizes 2–16 MiB. Chunk
size does not matter locally; 8 MiB is the default because a failed chunk
is cheap to repeat. The real time is set by the network; the plan should budget a few minutes each way for a ~1.27 GB pilot checkpoint (session 1 download was 80 s at 15 MiB/s). Reproduce with
`python scripts/bench_transfer.py`.

## Alternative: one long background run

Install once, train ~3 h in the background with checkpoints every 200
steps, reconnect the MCP login each hour only to poll `status.json`. It
saves ~4 installs (~0.8 CU) but depends on the watchdog and on
reconnecting the MCP login each hour. Only after session 1
proves the watchdog.

## After the GPU

- GGUF for llama.cpp / LM Studio on a Mac: `convert_hf_to_gguf.py` on the
  merged model, plus `--mmproj` for the vision tower. Runs on a local
  CPU, 0 CU.
- Compile rate is computed locally (TeX Live is not on the Colab
  image), from the prediction files pulled back after each eval.

## Secrets

None on the runtime. Pulling data and the base model needs no token, and
checkpoints leave the runtime through a local machine. An optional push of
checkpoints to a private Hub repo still exists (`CKPT_REPO` + `HF_TOKEN`
for `colab/session.sh`) but is not part of this plan. The only credential
involved is the short-lived runtime proxy token for the transfer, which
`get_runtime` returns and which is kept in the environment of one local
command.

## v2 pilot

The v2 pilot tests whether scaling to a 4B vision-language model with vision-tower
adaptation and repaired environment targets clears the quality gate within an
approved **7.0 CU** hard cap. Everything below runs through `--preset pilot-4b`
in `scripts/train.py`, `scripts/pilot_gate.py`, and the `pilot-smoke` /
`pilot-train` / `pilot-mid-eval` / `pilot-eval` modes in `colab/session.sh`
(tokenless flow, anonymous data pull).

### GPU preference and hardware-aware preset

When launching a Colab runtime, always prefer the best available AI Pro eligible
GPU first and fall back on `FAILED_PRECONDITION` in this order (never request
paid/on-demand billing):

**`H100` → `A100` → `G4` → `L4` → `T4`**

In practice H100/A100/G4/L4 are often refused and **T4 is the realistic default**,
so all planning numbers below use T4 conservatively, while `--preset pilot-4b`
adapts automatically at runtime to whichever GPU is assigned:

| Hardware tier | Detection | Precision (`--precision auto`) | Batch × grad_accum (eff. 16) | `max_pixels` |
|---|---|---|---:|---:|
| Ampere+ (`L4`, `A100`, `H100`, `G4` if `cc >= 8`) | `cc >= 8` | `bf16` | `4 × 4` (estimate for 24 GB+ cards) | `512×512` (`262,144`, estimate) |
| `T4` (default fallback) | `cc 7.5` | `fp16` | `2 × 8` (`1 × 16` with `--oom-fallback`) | `448×448` (`200,704`; `384×384` fallback) |

Checkpoint and resume artifacts are **identical across GPUs**: PEFT writes
float32 adapter weights under `checkpoint-<step>/` (no GPU name or precision
lock in the directory name or `ckpt.json`), and `--precision auto` decides from
the *current* device, so a run can start on a T4 and resume on an L4 (or the
reverse).

### Spec

| Item | Value |
|---|---|
| Base model | `Qwen/Qwen3-VL-4B-Instruct` (4.44B, Apache-2.0); preset default `unsloth/Qwen3-VL-4B-Instruct-unsloth-bnb-4bit` (verified at run time; override with `--model`) |
| Method | Unsloth 4-bit QLoRA (`--unsloth --load-in-4bit`), `r=32`, `alpha=32`, vision tower + language model (`--finetune-vision`), gradient checkpointing `"unsloth"`, `--precision auto` (`bf16` on `cc >= 8`, `fp16` on T4) |
| Checkpointing & resume | `--save-steps 40`, `--eval-steps 60`, `--save-every-minutes 10`; deterministic data order (`load_mix` with stable sort + seed `3407`) and `ResumableSampler` continue at `global_step * effective_batch` on resume without repeating examples |
| Session length (CU-clocked) | `min(35 minutes, remaining_cap_cu / measured_cu_per_hour)` passed as `--deadline-ts` (free T4 runtimes vanish around ~40 min). Take before/after ledger readings with `bash colab/bin/colab_usage.sh` (wraps `colab usage` without printing tokens, emails, or credential paths). Planning fallback rates when a reading is missing: T4 `1.5 CU/h`, L4 `2.33 CU/h` (estimates) |
| Data slice | Deterministic stratified 16,000-example slice (`8,000` MathWriting human, `4,000` CROHME, `4,000` IM2LATEX; seed `3407`) with `--repair-targets` so environment names are trained unspaced (`\begin{matrix}`, not `\begin { m a t r i x }`); v1 data files on disk stay untouched |
| Gate | MathWriting (n=250) normalized exact match `>= 48.5%` **and** raw compile rate `>= 99%` on all four test sets (n=250 each; v1 was 44.4% MathWriting EM and 95.2% raw compile on IM2LATEX/MathWriting) |

### Throughput, step count, and 7.0 CU budget

All throughput, step, and CU figures below are **planning estimates on T4 at
1.3 ex/s, to be measured in session 1** — not a fixed step cap (a faster GPU
such as an L4 may complete more steps within the same CU budget):

| Item | Estimate (to be measured in session 1) |
|---|---|
| T4 planning rate | `1.5 CU/h` (`35 min = 0.875 CU`, `25 min = 0.625 CU`; L4 fallback `2.33 CU/h`) |
| Throughput (T4) | ~1.3 ex/s (~12.3 s/step at effective batch 16) |
| Net training per 35-min session | ~25 min (~10 min setup, pip, anonymous data pull, model download, pack/transfer) |
| Steps / examples per train session | ~122 steps (~1,950 examples) |
| Train sessions | **6 × <=35 min** = `6 × 0.875 = 5.25 CU` (30-step smoke runs **inline in session 1**, adding 0 extra sessions) |
| Mid-pilot quick eval (optional) | MathWriting n=100 at the **end of train session 3** inside the same 35-min runtime (0 extra CU session) |
| Final eval session | **1 × ≈25 min** = `0.625 CU` (`pilot-eval` on 250 test images × 4 sources) |
| **Total planned steps / examples** | **~732 steps** (`pilot_steps_for_throughput(1.3)` = 731; `6 × 122 = 732`), **~11,712 examples (~73% of the 16k slice — still not the full 16k)** |
| **Total planned CU** | **`5.25 + 0.625 = 5.875 CU` <= `7.0 CU` hard cap** (1.125 CU headroom; do not plan a standalone smoke session) |

`--max-steps` is derived from `pilot_steps_for_throughput(ex_per_sec)` (6
sessions × 25 net min/session / 16 = 731 at 1.3 ex/s). Run the 30-step smoke
inline at the start of session 1 to measure actual `ex/s` and peak VRAM without
incurring a seventh GPU bill.

### Resuming across sessions

Pilot session 1 (T4) ended at **checkpoint-117** (measured speed 7.37 s/step
including eval, ~6.0–6.4 s/step between evals). The packed checkpoint is
`1,270,620,160` bytes (~1.27 GB, adapter + optimizer), sha256
`b4f0449f7945f3b6e2746f9237baa85f06f272d8a2ac75d7c3916a9d70069338`, stored
locally at `ckpt-pilot-box/ckpt.tar` (repo workdir; not committed).

Start session 2 only after the `max_pixels` fix and step-named checkpoint
packing are on `main` (otherwise `train.py` hits the read-only `max_pixels`
`AttributeError` on startup, and 10-minute mid-session pulls can race on a
shared `ckpt.tar`).

To resume session 2 on a new runtime without repeating seen examples:

```bash
# 1. From the local machine, upload the session-1 tar (default 8 workers):
python scripts/colab_transfer.py upload --src ckpt-pilot-box/ckpt.tar --remote-dir content/ckpt_in

# 2. On the runtime, verify and unpack into /content/ckpt-pilot:
CKPT_DIR=/content/ckpt-pilot bash colab/session.sh unpack

# 3. Start training (auto-resumes from checkpoint-117, no repeated examples):
REMAINING_CU=<remaining> CU_PER_HOUR=<measured> bash colab/session.sh pilot-train
```

### Decision rules (7.0 CU hard cap)

- **Session 1 throughput check (after inline smoke).** Measure real `ex/s` and
  pass `--measured-ex-per-sec <val>` (or `MEASURED_EX_PER_SEC=<val>`). If
  measured throughput is `>= 2.0 ex/s` (`<= 8 s/step`), later sessions fit more
  steps within the same wall-clock and CU cap (`>= 1,125` steps across 6
  sessions). If measured throughput is `< 0.8 ex/s` (`> 20 s/step`), stop the
  4B pilot and fall back to `Qwen/Qwen3-VL-2B-Instruct` with `r=32`,
  `--finetune-vision`, and `--repair-targets` — do not blow the 7.0 CU cap.
- **Session 3 mid-pilot early-stop check (heuristic on n=100 MathWriting, noisy).**
  At the end of train session 3 (inside the 35-min window before
  `delete_runtime`), run `bash colab/session.sh pilot-mid-eval` (MathWriting
  only, n=100; scores normalized EM and compile rate if `pdflatex` is present):
  - **EM `< 45%`** (stuck near v1 44.4% with no upward trend): **stop early**
    and do not spend train sessions 4–6.
  - **EM `>= 47%`**: **continue** to sessions 4–6.
  - **`45% <= EM < 47%`** (borderline): continue only if train/val loss is
    still clearly improving; otherwise stop early.
- **Final gate (unchanged).** Pull predictions back and run
  `python scripts/pilot_gate.py score <pred_dir>` on a machine with `pdflatex`
  installed. Pass requires MathWriting n=250 normalized EM `>= 48.5%` **and**
  raw compile rate `>= 99%` on all four test sets; `pilot_gate.py` refuses to
  report `PASS` if `pdflatex` is unavailable.
- **Hard cap.** Never exceed **7.0 CU** for the pilot.

### OOM fallback

If the 4B QLoRA run hits CUDA OOM on a 16 GB T4 at `max_pixels=448×448` and
`batch_size=2`, pass `--oom-fallback` to `scripts/train.py` (or set
`OOM_FALLBACK=1` when calling `colab/session.sh`). This drops `max_pixels` to
`384×384` (`147,456`), sets `--batch-size 1`, and raises `--grad-accum 16` to
keep effective batch size at 16. For `scripts/pilot_gate.py predict`,
`--oom-fallback` similarly drops `max_pixels` to `384×384` and caps batch size
at 4.
