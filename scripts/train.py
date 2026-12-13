#!/usr/bin/env python3
"""LoRA fine-tune of a Qwen3-VL model on image -> LaTeX pairs.

Colab (L4: bf16, T4: fp16, chosen automatically):
    python scripts/train.py --data /content/data --out /content/ckpt \
        --mix mathwriting=60000 crohme2019=all im2latex=30000 \
        --max-steps 3000 --save-steps 100 \
        --deadline-ts $(( $(date +%s) + 45*60 )) --unsloth
CPU smoke test (tiny random model, two steps):
    python scripts/train.py --data data/sample --split test --out /tmp/ckpt \
        --model trl-internal-testing/tiny-Qwen3VLForConditionalGeneration --max-steps 2 --cpu

Design for a runtime that can disappear:
- checkpoints every --save-steps in --out (adapter, optimizer, scheduler,
  scaler and RNG state). With no HF token the next session gets them back
  through ``scripts/colab_transfer.py``; optionally --hub-repo also pushes
  them to a PRIVATE Hub repo (hub_strategy="checkpoint");
- on start it resumes from the newest local checkpoint in --out, else from the
  Hub's ``last-checkpoint`` if --hub-repo is set, so a new session continues
  instead of starting over;
- --deadline-ts stops training cleanly (save + push) before a session cap;
- progress goes to ``<out>/status.json`` so a poller can read one small file.
The loss covers the answer tokens only (the prompt and image are masked).
Precision: bf16 on L4/A100, fp16 on T4 (--precision auto decides by compute
capability). No token is needed unless --hub-repo is used.
"""
import argparse
import glob
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mathocr.postprocess import repair as repair_latex  # noqa: E402
from mathocr.prompt import messages, prepare_image  # noqa: E402

# v2 pilot (Qwen3-VL-4B QLoRA) planning constants (throughput is an estimate
# until measured in session 1's inline 30-step smoke run).
PILOT_MODEL = "unsloth/Qwen3-VL-4B-Instruct-unsloth-bnb-4bit"
PILOT_FALLBACK_MODEL = "Qwen/Qwen3-VL-4B-Instruct"
PILOT_MIX = ["mathwriting=8000", "crohme2019=4000", "im2latex=4000"]
PILOT_SEED = 3407
PILOT_EFFECTIVE_BATCH = 16
PILOT_ESTIMATED_EX_PER_SEC = 1.3
PILOT_TRAIN_SESSIONS = 6
PILOT_NET_TRAIN_MINUTES_PER_SESSION = 25
PILOT_SMOKE_STEPS = 30
PILOT_MAX_PIXELS = 448 * 448
PILOT_AMPERE_MAX_PIXELS = 512 * 512
PILOT_OOM_MAX_PIXELS = 384 * 384
PILOT_T4_BATCH_SIZE = 2
PILOT_T4_GRAD_ACCUM = 8
PILOT_AMPERE_BATCH_SIZE = 4
PILOT_AMPERE_GRAD_ACCUM = 4


def pilot_steps_for_throughput(
    ex_per_sec=PILOT_ESTIMATED_EX_PER_SEC,
    sessions=PILOT_TRAIN_SESSIONS,
    net_minutes_per_session=PILOT_NET_TRAIN_MINUTES_PER_SESSION,
    effective_batch=PILOT_EFFECTIVE_BATCH,
):
    """Derive pilot --max-steps from (estimated or measured) examples/sec."""
    if ex_per_sec <= 0:
        raise ValueError(f"ex_per_sec must be positive, got {ex_per_sec}")
    total_examples = float(ex_per_sec) * (float(net_minutes_per_session) * 60.0) * int(sessions)
    return max(1, int(round(total_examples / int(effective_batch))))


PILOT_DEFAULT_MAX_STEPS = pilot_steps_for_throughput()

PRESETS = {
    "pilot-4b": {
        "model": PILOT_MODEL,
        "unsloth": True,
        "load_in_4bit": True,
        "finetune_vision": True,
        "lora_r": 32,
        "precision": "auto",
        "batch_size": 2,
        "grad_accum": 8,
        "max_pixels": PILOT_MAX_PIXELS,
        "mix": list(PILOT_MIX),
        "seed": PILOT_SEED,
        "repair_targets": True,
        "save_every_minutes": 10.0,
        "max_steps": PILOT_DEFAULT_MAX_STEPS,
        "warmup_steps": 15,
        "save_steps": 40,
        "eval_steps": 60,
        "logging_steps": 10,
    },
}


def status(out, **k):
    k["ts"] = time.time()
    tmp = os.path.join(out, "status.json.tmp")
    with open(tmp, "w") as f:
        json.dump(k, f, indent=1, default=str)
    os.replace(tmp, os.path.join(out, "status.json"))
    print("STATUS", json.dumps(k, default=str), flush=True)


def load_mix(data, split, mix, seed):
    """mix: ["mathwriting=60000", "crohme2019=all", ...]. Returns deterministically shuffled records."""
    rng = random.Random(seed)
    recs = []
    for spec in mix:
        src, _, n = spec.partition("=")
        path = os.path.join(data, f"{src}_{split}.jsonl")
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        rows = [json.loads(l) for l in open(path)]
        # Stable sort before shuffling so order is a pure function of (seed, records).
        rows.sort(key=lambda r: (str(r.get("source", "")), str(r.get("id", "")), str(r.get("image", ""))))
        rng.shuffle(rows)
        if n and n != "all":
            k = int(n)
            rows = rows if k <= len(rows) else rows * (k // len(rows)) + rows[: k % len(rows)]
            rows = rows[:k]
        recs += rows
    rng.shuffle(recs)
    return recs


def epoch_indices(num_examples, epoch=0, seed=0):
    """Deterministic index order for a given epoch (epoch 0 is identity over load_mix order)."""
    n = int(num_examples)
    if n <= 0:
        return []
    idxs = list(range(n))
    if int(epoch) > 0:
        random.Random(int(seed) + int(epoch)).shuffle(idxs)
    return idxs


def resumable_indices(num_examples, start_step=0, effective_batch=PILOT_EFFECTIVE_BATCH, seed=0):
    """Return the remaining deterministic dataset indices for the current epoch starting at start_step * effective_batch."""
    n = int(num_examples)
    if n <= 0:
        return []
    offset = max(0, int(start_step)) * int(effective_batch)
    epoch = offset // n
    within = offset % n
    return epoch_indices(n, epoch=epoch, seed=seed)[within:]


try:
    from torch.utils.data import Sampler as _BaseSampler
except ImportError:  # pragma: no cover
    _BaseSampler = object


class ResumableSampler(_BaseSampler):
    """Deterministic sequential/epoch sampler that resumes at start_offset without replaying seen examples."""

    def __init__(self, num_examples, start_offset=0, seed=0):
        self.num_examples = int(num_examples)
        self.start_offset = max(0, int(start_offset))
        self.seed = int(seed)
        self._calls = 0

    def _indices_for_call(self, call_idx):
        if self.num_examples <= 0:
            return []
        base_epoch = self.start_offset // self.num_examples
        if call_idx == 0:
            within = self.start_offset % self.num_examples
            return epoch_indices(self.num_examples, epoch=base_epoch, seed=self.seed)[within:]
        return epoch_indices(self.num_examples, epoch=base_epoch + call_idx, seed=self.seed)

    def __iter__(self):
        idxs = self._indices_for_call(self._calls)
        self._calls += 1
        return iter(idxs)

    def __len__(self):
        if self.num_examples <= 0:
            return 0
        if self._calls == 0:
            return self.num_examples - (self.start_offset % self.num_examples)
        return self.num_examples


def checkpoint_step(ckpt_dir):
    """Read global_step from trainer_state.json if available, else parse checkpoint-<step>."""
    if not ckpt_dir:
        return 0
    state_path = os.path.join(ckpt_dir, "trainer_state.json")
    if os.path.isfile(state_path):
        try:
            with open(state_path) as f:
                return int(json.load(f).get("global_step", 0))
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            pass
    base = os.path.basename(os.path.normpath(ckpt_dir))
    if "-" in base:
        try:
            return int(base.rsplit("-", 1)[-1])
        except ValueError:
            pass
    return 0


class Pairs:
    """Lazy dataset: images are opened only when a batch needs them."""

    def __init__(self, data, recs, target="latex_norm", repair_targets=False):
        self.data, self.recs, self.target = data, recs, target
        self.repair_targets = repair_targets

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, i):
        r = self.recs[i]
        latex = r[self.target]
        if self.repair_targets:
            latex = repair_latex(latex)
        return {"image": os.path.join(self.data, r["image"]), "latex": latex}


def augment(img, rng):
    """Cheap 'phone photo' noise: small rotation, paper tint, blur, JPEG.
    None of the public sets with a usable license are camera photos, so this
    is the only bridge to a picture of a notebook page."""
    import io
    from PIL import Image, ImageFilter
    if rng.random() < 0.5:
        img = img.rotate(rng.uniform(-3, 3), resample=Image.BICUBIC, expand=True,
                         fillcolor=(255, 255, 255))
    if rng.random() < 0.5:
        tint = tuple(rng.randint(225, 255) for _ in range(3))
        bg = Image.new("RGB", img.size, tint)
        img = Image.composite(img, bg, img.convert("L").point(lambda p: 255 if p < 200 else 0))
    if rng.random() < 0.3:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.0)))
    if rng.random() < 0.3:
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=rng.randint(40, 85))
        img = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    return img


class Collator:
    """Chat template with the image, labels only on the assistant answer."""

    def __init__(self, processor, max_len=1024, augment_p=0.0, seed=0, max_pixels=None):
        self.p, self.max_len, self.augment_p = processor, max_len, augment_p
        self.max_pixels = max_pixels
        self.rng = random.Random(seed)
        tok = processor.tokenizer
        self.start = tok.encode("<|im_start|>assistant\n", add_special_tokens=False)
        self.pad = tok.pad_token_id

    def __call__(self, batch):
        import torch
        from PIL import Image

        imgs = [prepare_image(Image.open(b["image"]), max_pixels=self.max_pixels) for b in batch]
        if self.augment_p:
            imgs = [augment(im, self.rng) if self.rng.random() < self.augment_p else im for im in imgs]
        msgs = [messages(im, b["latex"]) for im, b in zip(imgs, batch)]
        enc = self.p.apply_chat_template(msgs, tokenize=True, return_dict=True,
                                         return_tensors="pt", padding=True)
        ids = enc["input_ids"]
        labels = torch.full_like(ids, -100)
        s = self.start
        for row in range(ids.shape[0]):
            seq = ids[row].tolist()
            pos = None
            for j in range(len(seq) - len(s), -1, -1):  # last assistant turn
                if seq[j:j + len(s)] == s:
                    pos = j + len(s)
                    break
            if pos is not None:
                labels[row, pos:] = ids[row, pos:]
        labels[ids == self.pad] = -100
        if "attention_mask" in enc:
            labels[enc["attention_mask"] == 0] = -100
        enc["labels"] = labels
        return enc


def use_bf16(precision, cuda, capability=None):
    """bf16 on Ampere or newer (L4, A100, H100, G4 if cc >= 8), fp16 on a T4.
    torch reports bf16 as "supported" on a T4 through emulation, which is slow
    and not what we want, so decide on the compute capability, not on
    is_bf16_supported()."""
    if precision == "bf16":
        return bool(cuda)
    if precision == "fp16" or not cuda:
        return False
    if capability is None:
        import torch
        capability = torch.cuda.get_device_capability()
    return capability[0] >= 8


def pilot_hardware_profile(cuda, capability=None, device_name=None, oom_fallback=False):
    """Select hardware-aware pilot-4b batch/resolution/precision settings for the *current* device.

    Effective batch size stays 16 across all tiers so checkpoint resume offsets
    (global_step * 16) are identical when switching GPUs across sessions.
    """
    if oom_fallback:
        bf16 = use_bf16("auto", cuda, capability=capability)
        return {
            "tier": "oom_fallback",
            "device_name": device_name,
            "bf16": bf16,
            "batch_size": 1,
            "grad_accum": 16,
            "max_pixels": PILOT_OOM_MAX_PIXELS,
        }
    if not cuda:
        return {
            "tier": "cpu",
            "device_name": device_name or "cpu",
            "bf16": False,
            "batch_size": PILOT_T4_BATCH_SIZE,
            "grad_accum": PILOT_T4_GRAD_ACCUM,
            "max_pixels": PILOT_MAX_PIXELS,
        }
    if capability is None:
        import torch
        capability = torch.cuda.get_device_capability()
    if capability[0] >= 8:
        return {
            "tier": "ampere_plus",
            "device_name": device_name,
            "bf16": True,
            "batch_size": PILOT_AMPERE_BATCH_SIZE,
            "grad_accum": PILOT_AMPERE_GRAD_ACCUM,
            "max_pixels": PILOT_AMPERE_MAX_PIXELS,
        }
    return {
        "tier": "t4_fp16",
        "device_name": device_name,
        "bf16": False,
        "batch_size": PILOT_T4_BATCH_SIZE,
        "grad_accum": PILOT_T4_GRAD_ACCUM,
        "max_pixels": PILOT_MAX_PIXELS,
    }


def _explicit_flags(argv):
    flags = set()
    for tok in argv or ():
        if tok.startswith("--"):
            flags.add(tok.split("=", 1)[0])
    return flags


def apply_pilot_hardware_profile(args, argv=None, cuda=False, capability=None, device_name=None):
    """Apply runtime GPU profile to parsed pilot-4b args without overriding explicit CLI flags."""
    if args.preset != "pilot-4b":
        return None
    profile = pilot_hardware_profile(
        cuda=cuda,
        capability=capability,
        device_name=device_name,
        oom_fallback=bool(args.oom_fallback),
    )
    explicit = _explicit_flags(argv)
    if "--batch-size" not in explicit and "--grad-accum" not in explicit:
        args.batch_size = profile["batch_size"]
        args.grad_accum = profile["grad_accum"]
    if "--max-pixels" not in explicit:
        args.max_pixels = profile["max_pixels"]
    return profile


def verify_model_repo(model_id, api=None):
    """Verify a remote Hugging Face model repo exists before loading; local paths pass."""
    if os.path.isdir(model_id):
        return
    if api is None:
        from huggingface_hub import HfApi
        api = HfApi()
    try:
        from huggingface_hub.utils import GatedRepoError, RepositoryNotFoundError, RevisionNotFoundError
        not_found = (RepositoryNotFoundError, RevisionNotFoundError, GatedRepoError)
    except Exception:
        not_found = ()
    try:
        api.model_info(model_id)
    except not_found as exc:
        raise RuntimeError(
            f"Model repo '{model_id}' was not found or is inaccessible on Hugging Face Hub. "
            f"Pass --model <repo_id> (for example --model {PILOT_FALLBACK_MODEL}) to override."
        ) from exc
    except Exception as exc:
        # Surface 404/401/403 HTTP errors clearly even if wrapped, while allowing offline cache runs.
        msg = str(exc)
        if any(code in msg for code in ("404", "Repository Not Found", "not found")):
            raise RuntimeError(
                f"Model repo '{model_id}' was not found on Hugging Face Hub. "
                f"Pass --model <repo_id> (for example --model {PILOT_FALLBACK_MODEL}) to override."
            ) from exc


def latest_checkpoint(out):
    cks = sorted(glob.glob(os.path.join(out, "checkpoint-*")),
                 key=lambda p: int(p.rsplit("-", 1)[-1]))
    return cks[-1] if cks else None


class TimeBasedSaveCallback:
    """Opt-in trainer callback that triggers a checkpoint save at least every K minutes."""

    def __init__(self, interval_minutes, clock=time.monotonic):
        self.interval_seconds = float(interval_minutes) * 60.0 if interval_minutes else 0.0
        self._clock = clock
        self._last_save = None

    def on_train_begin(self, args, state, control, **kw):
        self._last_save = self._clock()
        return control

    def on_save(self, args, state, control, **kw):
        self._last_save = self._clock()
        return control

    def on_step_end(self, args, state, control, **kw):
        if self.interval_seconds <= 0:
            return control
        now = self._clock()
        if self._last_save is None:
            self._last_save = now
            return control
        if now - self._last_save >= self.interval_seconds:
            control.should_save = True
            self._last_save = now
        return control


def pull_hub_checkpoint(repo, out):
    """Fetch last-checkpoint/ from the private Hub repo into out/checkpoint-<step>."""
    from huggingface_hub import snapshot_download
    try:
        d = snapshot_download(repo, allow_patterns=["last-checkpoint/*"],
                              local_dir=os.path.join(out, "_hub"))
    except Exception as e:  # repo missing on the first session
        print("no hub checkpoint:", type(e).__name__, flush=True)
        return None
    src = os.path.join(d, "last-checkpoint")
    st = os.path.join(src, "trainer_state.json")
    if not os.path.exists(st):
        return None
    step = json.load(open(st))["global_step"]
    dst = os.path.join(out, f"checkpoint-{step}")
    if not os.path.exists(dst):
        os.rename(src, dst)
    return dst


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default=None, choices=sorted(PRESETS),
                    help="named training preset (e.g. pilot-4b); explicit flags override preset values")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--val-split", default="val")
    ap.add_argument("--val-per-source", type=int, default=64)
    ap.add_argument("--mix", nargs="+", default=["mathwriting=60000", "crohme2019=all", "im2latex=30000"])
    ap.add_argument("--model", default="Qwen/Qwen3-VL-2B-Instruct")
    ap.add_argument("--unsloth", action="store_true", help="load through Unsloth FastVisionModel")
    ap.add_argument("--load-in-4bit", action="store_true", help="QLoRA (T4); default bf16 LoRA")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--finetune-vision", action="store_true",
                    help="also adapt the vision tower (default: language model only)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-pixels", type=int, default=None,
                    help="optional pixel area cap applied to image resize and image processor (e.g. 200704 for 448x448)")
    ap.add_argument("--oom-fallback", action="store_true",
                    help="T4 OOM fallback: set max-pixels=384*384, batch-size=1, grad-accum=16 (explicit flags still override)")
    ap.add_argument("--pilot-smoke", action="store_true",
                    help="30-step smoke mode for measuring s/step and VRAM before full pilot training")
    ap.add_argument("--measured-ex-per-sec", type=float, default=None,
                    help=f"derive --max-steps for {PILOT_TRAIN_SESSIONS} pilot train sessions from measured examples/sec")
    ap.add_argument("--repair-targets", action="store_true",
                    help="re-glue spaced environment names (e.g. \\begin { m a t r i x }) in training targets")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-steps", type=int, default=3000)
    ap.add_argument("--warmup-steps", type=int, default=50)
    ap.add_argument("--save-steps", type=int, default=250)
    ap.add_argument("--eval-steps", type=int, default=500)
    ap.add_argument("--logging-steps", type=int, default=10)
    ap.add_argument("--hub-repo", default=None,
                    help="optional PRIVATE repo for checkpoints (needs HF_TOKEN); without it "
                         "checkpoints stay in --out and are moved with scripts/colab_transfer.py")
    ap.add_argument("--precision", default="auto", choices=["auto", "bf16", "fp16"],
                    help="auto: bf16 on compute capability >= 8 (L4), fp16 otherwise (T4)")
    ap.add_argument("--deadline-ts", type=float, default=None)
    ap.add_argument("--save-every-minutes", type=float, default=None,
                    help="opt-in: save a checkpoint at least every K minutes (default: off)")
    ap.add_argument("--target", default="latex_norm", choices=["latex_norm", "latex"],
                    help="train on the normalized label (one output convention for all "
                         "sources) or the raw dataset label")
    ap.add_argument("--augment-p", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    return ap


def parse_args(argv=None):
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--preset", default=None, choices=sorted(PRESETS))
    pre.add_argument("--oom-fallback", action="store_true")
    pre.add_argument("--pilot-smoke", action="store_true")
    pre.add_argument("--measured-ex-per-sec", type=float, default=None)
    known, _ = pre.parse_known_args(argv)

    ap = build_parser()
    defaults = {}
    if known.preset:
        defaults.update(PRESETS[known.preset])
    if known.oom_fallback:
        defaults.update({
            "max_pixels": PILOT_OOM_MAX_PIXELS,
            "batch_size": 1,
            "grad_accum": 16,
        })
    if known.measured_ex_per_sec is not None:
        defaults["max_steps"] = pilot_steps_for_throughput(known.measured_ex_per_sec)
    if known.pilot_smoke:
        defaults.update({
            "max_steps": PILOT_SMOKE_STEPS,
            "warmup_steps": 5,
            "save_steps": 1000,
            "eval_steps": 1000,
        })
    if defaults:
        ap.set_defaults(**defaults)
    return ap.parse_args(argv)


class SkipScalerWithoutGradScaler:
    """Resume that tolerates scaler.pt when this run has no GradScaler.

    An fp16 (T4) checkpoint carries scaler.pt. A bf16 run (L4, A100, G4) has
    no GradScaler (accelerator.scaler is None), so Trainer._load_scaler fails
    with "'NoneType' object has no attribute 'load_state_dict'". bf16 needs no
    loss scaling, so the scaler state is skipped. With a GradScaler (fp16) the
    state is loaded as usual. Optimizer, scheduler and RNG state are loaded by
    the unchanged Trainer methods.
    """

    def _load_scaler(self, checkpoint):
        try:
            scaler = self.accelerator.scaler
        except AttributeError:
            scaler = None
        if scaler is None:
            return
        super()._load_scaler(checkpoint)


def set_image_processor_max_pixels(ip, max_pixels):
    try:
        ip.max_pixels = max_pixels
    except AttributeError:
        if isinstance(getattr(ip, "size", None), dict) and "longest_edge" in ip.size:
            ip.size = {**ip.size, "longest_edge": max_pixels}


def main(argv=None):
    raw_argv = sys.argv[1:] if argv is None else list(argv)
    a = parse_args(raw_argv)
    os.makedirs(a.out, exist_ok=True)

    import torch
    from transformers import (AutoModelForImageTextToText, AutoProcessor, Trainer,
                              TrainerCallback, TrainingArguments)

    status(a.out, phase="load_model", model=a.model, preset=a.preset)
    verify_model_repo(a.model)
    cuda = torch.cuda.is_available() and not a.cpu
    capability = torch.cuda.get_device_capability() if cuda else None
    device_name = torch.cuda.get_device_name(0) if cuda else "cpu"
    hw_profile = apply_pilot_hardware_profile(
        a, argv=raw_argv, cuda=cuda, capability=capability, device_name=device_name,
    )
    bf16 = use_bf16(a.precision, cuda, capability=capability)
    compute_dtype = torch.bfloat16 if bf16 else (torch.float16 if cuda else torch.float32)
    targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    if a.unsloth:
        from unsloth import FastVisionModel
        model, processor = FastVisionModel.from_pretrained(
            a.model, load_in_4bit=a.load_in_4bit, use_gradient_checkpointing="unsloth",
            dtype=compute_dtype if cuda else None)
        model = FastVisionModel.get_peft_model(
            model, finetune_vision_layers=a.finetune_vision, finetune_language_layers=True,
            finetune_attention_modules=True, finetune_mlp_modules=True,
            r=a.lora_r, lora_alpha=a.lora_r, lora_dropout=0, bias="none", random_state=a.seed)
        FastVisionModel.for_training(model)
    else:
        from peft import LoraConfig, get_peft_model
        processor = AutoProcessor.from_pretrained(a.model)
        kw = {"dtype": compute_dtype}
        if a.load_in_4bit:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=kw["dtype"])
        model = AutoModelForImageTextToText.from_pretrained(a.model, **kw)
        # language-model linear layers only, unless the vision tower is requested
        pattern = (r".*\.(%s)$" % "|".join(targets)) if a.finetune_vision else \
            (r"^(?!.*visual).*\.(%s)$" % "|".join(targets))
        model = get_peft_model(model, LoraConfig(r=a.lora_r, lora_alpha=a.lora_r, lora_dropout=0.0,
                                                 target_modules=pattern, task_type="CAUSAL_LM"))
        if cuda:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.enable_input_require_grads()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    processor.tokenizer.padding_side = "right"
    if a.max_pixels is not None and hasattr(processor, "image_processor"):
        ip = processor.image_processor
        if hasattr(ip, "max_pixels"):
            set_image_processor_max_pixels(ip, a.max_pixels)

    train = Pairs(a.data, load_mix(a.data, a.split, a.mix, a.seed), a.target,
                  repair_targets=a.repair_targets)
    val_recs = []
    for spec in a.mix:
        p = os.path.join(a.data, f"{spec.split('=')[0]}_{a.val_split}.jsonl")
        if os.path.exists(p):
            val_recs += [json.loads(l) for l in open(p)][: a.val_per_source]
    val = Pairs(a.data, val_recs, a.target, repair_targets=a.repair_targets) if val_recs else None

    resume = latest_checkpoint(a.out)
    if not resume and a.hub_repo:
        resume = pull_hub_checkpoint(a.hub_repo, a.out)
    resume_step = checkpoint_step(resume)
    effective_batch = a.batch_size * a.grad_accum
    resume_offset = resume_step * effective_batch

    class Deadline(TrainerCallback):
        def on_step_end(self, args, state, control, **kw):
            if state.global_step % a.logging_steps == 0:
                status(a.out, phase="train", step=state.global_step, max_steps=state.max_steps,
                       loss=next((h["loss"] for h in reversed(state.log_history) if "loss" in h), None),
                       elapsed=time.time() - t0)
            if a.deadline_ts and time.time() > a.deadline_ts:
                control.should_save = True
                control.should_training_stop = True
            return control

    class ResumableTrainer(SkipScalerWithoutGradScaler, Trainer):
        def __init__(self, *t_args, start_offset=0, sampler_seed=0, **t_kwargs):
            super().__init__(*t_args, **t_kwargs)
            self._start_offset = int(start_offset)
            self._sampler_seed = int(sampler_seed)

        def _get_train_sampler(self, *s_args, **s_kwargs):
            return ResumableSampler(
                len(self.train_dataset),
                start_offset=self._start_offset,
                seed=self._sampler_seed,
            )

    args = TrainingArguments(
        output_dir=a.out, per_device_train_batch_size=a.batch_size,
        per_device_eval_batch_size=a.batch_size, gradient_accumulation_steps=a.grad_accum,
        learning_rate=a.lr, max_steps=a.max_steps, warmup_steps=a.warmup_steps,
        lr_scheduler_type="cosine", weight_decay=0.0, logging_steps=a.logging_steps,
        save_strategy="steps", save_steps=a.save_steps, save_total_limit=2,
        eval_strategy="steps" if val else "no", eval_steps=a.eval_steps,
        bf16=bf16, fp16=cuda and not bf16, use_cpu=not cuda,
        optim="adamw_torch_fused" if cuda else "adamw_torch",
        dataloader_num_workers=a.workers if cuda else 0, remove_unused_columns=False,
        ignore_data_skip=True,
        report_to="none", seed=a.seed,
        push_to_hub=bool(a.hub_repo), hub_model_id=a.hub_repo, hub_strategy="checkpoint",
        hub_private_repo=True,
    )
    callbacks = [Deadline()]
    if a.save_every_minutes and a.save_every_minutes > 0:
        class _TimeSave(TimeBasedSaveCallback, TrainerCallback):
            pass
        callbacks.append(_TimeSave(a.save_every_minutes))

    trainer = ResumableTrainer(
        model=model, args=args, train_dataset=train, eval_dataset=val,
        data_collator=Collator(processor, augment_p=a.augment_p, seed=a.seed,
                               max_pixels=a.max_pixels),
        callbacks=callbacks,
        start_offset=resume_offset,
        sampler_seed=a.seed,
    )
    status(a.out, phase="train_start", n_train=len(train), n_val=len(val) if val else 0,
           trainable=trainable, total=total, resume=resume, resume_step=resume_step,
           resume_offset=resume_offset, bf16=bf16,
           hw_tier=hw_profile["tier"] if hw_profile else None,
           batch_size=a.batch_size, grad_accum=a.grad_accum, max_pixels=a.max_pixels)
    t0 = time.time()
    trainer.train(resume_from_checkpoint=resume)
    trainer.save_model(os.path.join(a.out, "adapter"))
    processor.save_pretrained(os.path.join(a.out, "adapter"))
    H = trainer.state.log_history
    res = {
        "steps": trainer.state.global_step, "train_seconds_this_session": round(time.time() - t0, 1),
        "seconds_per_step": round((time.time() - t0) / max(1, trainer.state.global_step - resume_step), 3),
        "loss": [(h["step"], h["loss"]) for h in H if "loss" in h],
        "eval_loss": [(h["step"], h["eval_loss"]) for h in H if "eval_loss" in h],
        "trainable_params": trainable, "total_params": total, "n_train": len(train),
        "peak_vram_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2) if cuda else None,
        "finished": trainer.state.global_step >= a.max_steps,
    }
    json.dump(res, open(os.path.join(a.out, "train_metrics.json"), "w"), indent=1)
    if a.hub_repo and res["finished"]:
        trainer.push_to_hub(commit_message="final adapter")
    status(a.out, phase="done" if res["finished"] else "paused", **{k: res[k] for k in
           ("steps", "seconds_per_step", "peak_vram_gb", "finished")})


if __name__ == "__main__":
    main()
