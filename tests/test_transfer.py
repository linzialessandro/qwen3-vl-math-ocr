"""Checkpoint round trip through a local mock of the Colab HTTP interface."""
import importlib.util
import json
import os
import sys

import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "colab"))
import ckpt_pack  # noqa: E402
import colab_transfer as ct  # noqa: E402
from mock_colab_server import make_server  # noqa: E402


def _fake_ckpt(root, steps=(200, 400), size=300_000):
    for s in steps:
        d = os.path.join(root, "ckpt", f"checkpoint-{s}")
        os.makedirs(d)
        json.dump({"global_step": s}, open(os.path.join(d, "trainer_state.json"), "w"))
        for name in ("adapter_model.safetensors", "optimizer.pt", "scheduler.pt"):
            open(os.path.join(d, name), "wb").write(os.urandom(size))
    os.makedirs(os.path.join(root, "ckpt", "adapter"))
    open(os.path.join(root, "ckpt", "adapter", "adapter_config.json"), "w").write("{}")


@pytest.fixture
def server(tmp_path, monkeypatch):
    remote = tmp_path / "runtime"
    remote.mkdir()
    srv, url = make_server(str(remote), "secret-token")
    monkeypatch.setenv("COLAB_RUNTIME_URL", url)
    monkeypatch.setenv("COLAB_PROXY_TOKEN", "secret-token")
    yield remote
    srv.shutdown()


def test_download_then_resume_on_new_runtime(server, tmp_path):
    _fake_ckpt(str(server))
    meta = ckpt_pack.pack(str(server / "ckpt"), str(server / "ckpt_pack"))
    assert meta["step"] == 400  # newest only
    assert meta["tar"] == "ckpt-step-400.tar"
    assert (server / "ckpt_pack" / "ckpt-step-400.tar").is_file()
    assert (server / "ckpt_pack" / "ckpt-step-400.json").is_file()
    assert not (server / "ckpt_pack" / "ckpt.tar").exists()
    out = tmp_path / "local"
    got = ct.download("ckpt_pack", str(out), chunk=100_000, workers=3)
    assert got["sha256"] == meta["sha256"]

    # a second, empty runtime: reuse the same mock root, different directory layout
    new = tmp_path / "runtime2"
    new.mkdir()
    ct.upload(str(out / "ckpt.tar"), "ckpt_in", chunk=100_000, workers=3)
    ckpt_pack.unpack(str(server / "ckpt_in"), str(new / "ckpt"))
    assert ckpt_pack.newest_checkpoint(str(new / "ckpt")).endswith("checkpoint-400")
    assert os.path.exists(new / "ckpt" / "adapter" / "adapter_config.json")


def test_corrupt_download_is_rejected(server, tmp_path):
    _fake_ckpt(str(server))
    ckpt_pack.pack(str(server / "ckpt"), str(server / "ckpt_pack"))
    meta = json.load(open(server / "ckpt_pack" / "ckpt.json"))
    meta["sha256"] = "0" * 64
    json.dump(meta, open(server / "ckpt_pack" / "ckpt.json", "w"))
    with pytest.raises(SystemExit, match="CHECKSUM"):
        ct.download("ckpt_pack", str(tmp_path / "bad"), chunk=100_000)


def test_wrong_token_is_refused(server, tmp_path, monkeypatch):
    _fake_ckpt(str(server))
    ckpt_pack.pack(str(server / "ckpt"), str(server / "ckpt_pack"))
    monkeypatch.setenv("COLAB_PROXY_TOKEN", "nope")
    with pytest.raises(SystemExit, match="token expired"):
        ct.download("ckpt_pack", str(tmp_path / "x"))


def test_unpack_detects_bad_part(server, tmp_path):
    _fake_ckpt(str(server))
    meta = ckpt_pack.pack(str(server / "ckpt"), str(server / "ckpt_pack"))
    ct.upload(str(server / "ckpt_pack" / meta["tar"]), "ckpt_in", chunk=50_000)
    p = server / "ckpt_in" / "part-00001"
    b = bytearray(p.read_bytes())
    b[0] ^= 1
    p.write_bytes(bytes(b))
    with pytest.raises(SystemExit, match="MISMATCH"):
        ckpt_pack.unpack(str(server / "ckpt_in"), str(tmp_path / "out"))


def test_upload_default_workers_is_8():
    import inspect
    sig = inspect.signature(ct.upload)
    assert sig.parameters["workers"].default == 8
