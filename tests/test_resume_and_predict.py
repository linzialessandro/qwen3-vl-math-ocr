"""Tests for bf16 resume of an fp16 checkpoint (scaler.pt) and predict.py --max-pixels."""
import os
import random
import sys

import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

import predict as predict_mod  # noqa: E402
import train as train_mod  # noqa: E402


class _TinyData(torch.utils.data.Dataset):
    def __len__(self):
        return 16

    def __getitem__(self, i):
        g = torch.Generator().manual_seed(i)
        x = torch.randn(4, generator=g)
        return {"x": x, "labels": x.sum()}


class _TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(4, 1)

    def forward(self, x, labels=None):
        y = self.lin(x).squeeze(-1)
        return {"loss": ((y - labels) ** 2).mean(), "logits": y}


class _SafeTrainer(train_mod.SkipScalerWithoutGradScaler, transformers.Trainer):
    pass


class _Snapshot(transformers.TrainerCallback):
    """Record optimizer, scheduler, RNG and scaler state before the first resumed step."""

    def __init__(self):
        self.trainer = None
        self.state = None

    def on_step_begin(self, args, state, control, **kw):
        if self.state is None:
            tr = self.trainer
            scaler = getattr(tr.accelerator, "scaler", None)
            self.state = {
                "step": state.global_step,
                "opt_steps": sorted(float(v["step"]) for v in tr.optimizer.state_dict()["state"].values()),
                "sched_epoch": tr.lr_scheduler.state_dict()["last_epoch"],
                "torch_rng": torch.get_rng_state().clone(),
                "py_rng": random.getstate(),
                "scaler": scaler.state_dict() if scaler is not None else None,
            }
        return control


def _args(out):
    return transformers.TrainingArguments(
        output_dir=str(out), max_steps=4, per_device_train_batch_size=2, save_steps=2,
        report_to="none", use_cpu=True,
    )


@pytest.fixture
def fp16_checkpoint(tmp_path):
    """A checkpoint saved without a scaler, plus a scaler.pt as an fp16 (T4) run writes it."""
    src = tmp_path / "src"
    transformers.Trainer(model=_TinyModel(), args=_args(src), train_dataset=_TinyData()).train()
    ck = src / "checkpoint-2"
    assert not (ck / "scaler.pt").exists()
    torch.save(torch.amp.GradScaler("cpu", init_scale=128.0).state_dict(), ck / "scaler.pt")
    return ck


def _resume(cls, ck, out, scaler=None):
    snap = _Snapshot()
    tr = cls(model=_TinyModel(), args=_args(out), train_dataset=_TinyData(), callbacks=[snap])
    snap.trainer = tr
    if scaler is not None:
        orig = tr._prepare_for_training

        def prep(*a, **k):  # stand in for the GradScaler an fp16 run creates
            tr.accelerator.scaler = scaler
            return orig(*a, **k)

        tr._prepare_for_training = prep
    torch.manual_seed(0)
    random.seed(0)
    tr.train(resume_from_checkpoint=str(ck))
    return tr, snap.state


def test_plain_trainer_crashes_on_fp16_scaler_without_grad_scaler(fp16_checkpoint, tmp_path):
    with pytest.raises(AttributeError, match="'NoneType' object has no attribute 'load_state_dict'"):
        _resume(transformers.Trainer, fp16_checkpoint, tmp_path / "plain")


def test_bf16_resume_skips_fp16_scaler_and_restores_other_state(fp16_checkpoint, tmp_path):
    tr, s = _resume(_SafeTrainer, fp16_checkpoint, tmp_path / "bf16")
    assert tr.state.global_step == 4
    assert s["step"] == 2
    assert s["opt_steps"] == [2.0, 2.0]
    assert s["sched_epoch"] == 2
    rng = torch.load(fp16_checkpoint / "rng_state.pth", weights_only=False)
    assert torch.equal(s["torch_rng"], rng["cpu"])
    assert s["py_rng"] == rng["python"]
    assert s["scaler"] is None


def test_fp16_resume_still_loads_scaler(fp16_checkpoint, tmp_path):
    scaler = torch.amp.GradScaler("cpu", init_scale=65536.0)
    tr, s = _resume(_SafeTrainer, fp16_checkpoint, tmp_path / "fp16", scaler=scaler)
    assert tr.state.global_step == 4
    assert s["scaler"]["scale"] == 128.0
    assert s["opt_steps"] == [2.0, 2.0]
    assert s["sched_epoch"] == 2


def test_resume_without_scaler_file_is_unchanged(fp16_checkpoint, tmp_path):
    os.remove(fp16_checkpoint / "scaler.pt")
    tr, s = _resume(_SafeTrainer, fp16_checkpoint, tmp_path / "noscaler")
    assert tr.state.global_step == 4
    assert s["opt_steps"] == [2.0, 2.0]


def test_train_uses_skip_scaler_mixin():
    import inspect
    src = inspect.getsource(train_mod.main)
    assert "class ResumableTrainer(SkipScalerWithoutGradScaler, Trainer):" in src


class _ReadOnlyProcessor:
    """transformers 5 style: max_pixels is a read-only property backed by size."""

    def __init__(self):
        self.size = {"shortest_edge": 3136, "longest_edge": 100000}

    @property
    def max_pixels(self):
        return self.size["longest_edge"]


class _WritableProcessor:
    def __init__(self):
        self.max_pixels = 100000


def _run_predict(monkeypatch, tmp_path, ip, max_pixels):
    class Proc:
        image_processor = ip

        class tokenizer:
            padding_side = "right"

    monkeypatch.setattr(predict_mod, "load", lambda *a, **k: (Proc(), object()))
    data = tmp_path / "data"
    data.mkdir()
    argv = ["predict.py", "--data", str(data), "--out", str(tmp_path / "out"), "--device", "cpu"]
    if max_pixels is not None:
        argv += ["--max-pixels", str(max_pixels)]
    monkeypatch.setattr(sys, "argv", argv)
    predict_mod.main()


def test_predict_max_pixels_with_read_only_property(monkeypatch, tmp_path):
    ip = _ReadOnlyProcessor()
    _run_predict(monkeypatch, tmp_path, ip, 448 * 448)
    assert ip.size == {"shortest_edge": 3136, "longest_edge": 448 * 448}
    assert ip.max_pixels == 448 * 448


def test_predict_max_pixels_with_writable_attribute(monkeypatch, tmp_path):
    ip = _WritableProcessor()
    _run_predict(monkeypatch, tmp_path, ip, 384 * 384)
    assert ip.max_pixels == 384 * 384


def test_predict_reuses_train_helper():
    assert predict_mod.set_image_processor_max_pixels is train_mod.set_image_processor_max_pixels
