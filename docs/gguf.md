# Exporting and running GGUF on a Mac

`scripts/export_gguf.py` merges a LoRA adapter into `Qwen/Qwen3-VL-2B-Instruct`
and converts the merged checkpoint with `llama.cpp` into:

- language GGUF files (`Q4_K_M` and `Q8_0` by default), and
- the vision projector (`mmproj`) GGUF file.

All conversion and quantization steps run on CPU.

## Prerequisites

Qwen3-VL multimodal support landed in `llama.cpp` in
[PR #16780](https://github.com/ggml-org/llama.cpp/pull/16780). Use a recent
checkout of `llama.cpp` and build `llama-quantize` (and `llama-mtmd-cli` if
running from the command line):

```bash
git clone https://github.com/ggml-org/llama.cpp
cmake -B llama.cpp/build -S llama.cpp
cmake --build llama.cpp/build --target llama-quantize llama-mtmd-cli -j
pip install -r llama.cpp/requirements/requirements-convert_hf_to_gguf.txt
```

## Export

Inspect the planned commands first with `--dry-run`:

```bash
python scripts/export_gguf.py \
  --adapter ckpt/adapter \
  --out export/gguf \
  --llama-cpp ./llama.cpp \
  --dry-run
```

Run the actual merge, conversion, and quantization:

```bash
python scripts/export_gguf.py \
  --adapter ckpt/adapter \
  --out export/gguf \
  --llama-cpp ./llama.cpp
```

This writes:

- `export/gguf/qwen3-vl-math-ocr-Q4_K_M.gguf`
- `export/gguf/qwen3-vl-math-ocr-Q8_0.gguf`
- `export/gguf/qwen3-vl-math-ocr-mmproj-f16.gguf`

By default the intermediate F16 language GGUF is removed once quantization
succeeds; pass `--keep-f16` to retain it. If you already merged the adapter
into a Hugging Face directory, pass `--skip-merge --merged-dir <dir>`.

## Running on a Mac with `llama-mtmd-cli`

Install or build a recent `llama.cpp` on macOS (Homebrew `brew install llama.cpp`
or build from source with Metal enabled by default on Apple Silicon), then pass
both the language GGUF and the `mmproj` file:

```bash
llama-mtmd-cli \
  -m qwen3-vl-math-ocr-Q4_K_M.gguf \
  --mmproj qwen3-vl-math-ocr-mmproj-f16.gguf \
  -c 4096 \
  --image-max-tokens 1024 \
  --image formula.png \
  --temp 0 \
  -p "Transcribe the mathematical formula in this image into LaTeX. Output only the LaTeX code, without \$ signs or any explanation."
```

Pass `-c 4096 --image-max-tokens 1024` because `llama-mtmd-cli` otherwise
allocates the model's full default context window and can be OOM-killed
(exit 137 with no output).

Use `Q8_0` instead of `Q4_K_M` if you want minimal quantization loss; both fit
easily in unified memory on any Apple Silicon Mac. For an OpenAI-compatible
local server, swap `llama-mtmd-cli` for `llama-server` with the same `-m`,
`--mmproj`, `-c 4096`, and `--image-max-tokens 1024` flags.

### GGUF checks

Both `Q4_K_M` and `Q8_0` were smoke-tested with `llama-mtmd-cli` using the
flags above on four held-out test images (one each from CROHME 2019, CROHME
2023, IM2LATEX-100K, and MathWriting). Both produced valid LaTeX on all four
images, matching the reference exactly on CROHME 2023 and IM2LATEX-100K and
differing by one symbol on CROHME 2019 and MathWriting.

## Running on a Mac with LM Studio

1. Update LM Studio to a recent release whose bundled `llama.cpp` runtime
   supports Qwen3-VL vision projectors.
2. Place the language GGUF (`qwen3-vl-math-ocr-Q4_K_M.gguf` or `Q8_0`) and
   the `qwen3-vl-math-ocr-mmproj-f16.gguf` file in the same folder under your
   LM Studio models directory (or import the folder as a local model).
3. Load the model in LM Studio and confirm the vision / image-input badge is
   active (this indicates the `mmproj` file was picked up).
4. Set **Temperature** to `0` (greedy decoding), attach a cropped formula image,
   and use the prompt:

   ```text
   Transcribe the mathematical formula in this image into LaTeX. Output only the LaTeX code, without $ signs or any explanation.
   ```

## License

The export script is MIT-licensed. Any weights fine-tuned on
`linzialessandro/math-ocr-data` are subject to **CC BY-NC-SA 4.0**
(non-commercial, with attribution to MathWriting, CROHME, and IM2LATEX-100K).
