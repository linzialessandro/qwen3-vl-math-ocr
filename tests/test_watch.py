"""Tests for colab_transfer watch mode, runtime pack helper, and time-based save callback."""
import json
import os
import sys
from types import SimpleNamespace

import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "colab"))
import ckpt_pack  # noqa: E402
import colab_transfer as ct  # noqa: E402
import train as train_mod  # noqa: E402
from mock_colab_server import make_server  # noqa: E402


def _make_ckpt(root, step, complete=True, size=20_000):
    d = os.path.join(root, "ckpt", f"checkpoint-{step}")
    os.makedirs(d, exist_ok=True)
    if complete:
        with open(os.path.join(d, "trainer_state.json"), "w") as f:
            json.dump({"global_step": step}, f)
    with open(os.path.join(d, "adapter_model.safetensors"), "wb") as f:
        f.write(os.urandom(size))
    with open(os.path.join(d, "optimizer.pt"), "wb") as f:
        f.write(os.urandom(size))


def _write_status(root, **fields):
    ckpt_dir = os.path.join(root, "ckpt")
    os.makedirs(ckpt_dir, exist_ok=True)
    with open(os.path.join(ckpt_dir, "status.json"), "w") as f:
        json.dump(fields, f)


def _auto_packer(remote_root):
    """Server hook: pack newest checkpoint whenever pack_request.json is PUT."""
    def on_put(rel_path, _full_path):
        if rel_path.endswith("pack_request.json"):
            ckpt_pack.pack_if_needed(
                os.path.join(remote_root, "ckpt"),
                os.path.join(remote_root, "ckpt_pack"),
            )
    return on_put


def test_watch_picks_newest_complete_step_and_exits_when_done(tmp_path, monkeypatch):
    remote = tmp_path / "runtime"
    remote.mkdir()
    _make_ckpt(str(remote), 200, complete=True)
    _make_ckpt(str(remote), 400, complete=True)
    _make_ckpt(str(remote), 500, complete=False)  # incomplete: no trainer_state.json
    _write_status(str(remote), phase="train", step=400)

    srv, url = make_server(str(remote), "tok-newest", on_put=_auto_packer(str(remote)))
    monkeypatch.setenv("COLAB_RUNTIME_URL", url)
    monkeypatch.setenv("COLAB_PROXY_TOKEN", "tok-newest")
    out = tmp_path / "local"

    ticks = [0]

    def fake_sleep(_s):
        ticks[0] += 1
        if ticks[0] == 1:
            # Complete step 600 and mark training done before next poll
            _make_ckpt(str(remote), 600, complete=True)
            _write_status(str(remote), phase="done", finished=True, steps=600)

    try:
        res = ct.watch(
            out=str(out),
            interval=0.01,
            remote_dir="ckpt_pack",
            ckpt_dir="ckpt",
            max_failures=3,
            pack_timeout=5.0,
            pack_poll=0.01,
            chunk=16_384,
            workers=2,
            retries=1,
            sleep_fn=fake_sleep,
        )
    finally:
        srv.shutdown()

    assert res["reason"] == "done"
    assert res["last_good_step"] == 600
    assert (out / "ckpt.tar").is_file()
    st = json.loads((out / "ckpt.json").read_text())
    assert st["step"] == 600
    assert st["sha256"] == ct.sha256_file(str(out / "ckpt.tar"))
    assert st["bytes"] == os.path.getsize(out / "ckpt.tar")
    assert "time" in st and st["time"].endswith("Z")
    # No leftover temp files
    assert not any(".tmp." in p.name for p in out.iterdir())


def test_watch_sha_mismatch_keeps_previous_good_tar(tmp_path, monkeypatch):
    remote = tmp_path / "runtime"
    remote.mkdir()
    _make_ckpt(str(remote), 200, complete=True)
    _write_status(str(remote), phase="train", step=200)

    srv, url = make_server(str(remote), "tok-sha", on_put=_auto_packer(str(remote)))
    monkeypatch.setenv("COLAB_RUNTIME_URL", url)
    monkeypatch.setenv("COLAB_PROXY_TOKEN", "tok-sha")
    out = tmp_path / "local"

    try:
        # Poll 1: pull good step 200
        res1 = ct.watch(
            out=str(out),
            interval=0.01,
            remote_dir="ckpt_pack",
            ckpt_dir="ckpt",
            chunk=16_384,
            workers=2,
            retries=1,
            sleep_fn=lambda _s: None,
            max_polls=1,
        )
        assert res1["last_good_step"] == 200
        good_bytes = (out / "ckpt.tar").read_bytes()
        good_status = json.loads((out / "ckpt.json").read_text())

        # Create step 400 and pack it, then corrupt the runtime-side sha256
        _make_ckpt(str(remote), 400, complete=True)
        ckpt_pack.pack(str(remote / "ckpt"), str(remote / "ckpt_pack"))
        meta_path = remote / "ckpt_pack" / "ckpt-step-400.json"
        meta = json.loads(meta_path.read_text())
        meta["sha256"] = "0" * 64
        meta_path.write_text(json.dumps(meta))
        _write_status(str(remote), phase="done", finished=True, steps=400)

        # Poll 2: sha mismatch must NOT overwrite step 200 tar or status
        res2 = ct.watch(
            out=str(out),
            interval=0.01,
            remote_dir="ckpt_pack",
            ckpt_dir="ckpt",
            chunk=16_384,
            workers=2,
            retries=1,
            sleep_fn=lambda _s: None,
            max_polls=1,
        )
    finally:
        srv.shutdown()

    assert res2["reason"] == "done"
    assert res2["last_good_step"] == 200
    assert (out / "ckpt.tar").read_bytes() == good_bytes
    assert json.loads((out / "ckpt.json").read_text()) == good_status
    assert not any(".tmp." in p.name for p in out.iterdir())


def test_watch_atomic_replace_uses_temp_file_and_os_replace(tmp_path, monkeypatch):
    remote = tmp_path / "runtime"
    remote.mkdir()
    _make_ckpt(str(remote), 100, complete=True)
    _write_status(str(remote), phase="done", finished=True, steps=100)

    srv, url = make_server(str(remote), "tok-atomic", on_put=_auto_packer(str(remote)))
    monkeypatch.setenv("COLAB_RUNTIME_URL", url)
    monkeypatch.setenv("COLAB_PROXY_TOKEN", "tok-atomic")
    out = tmp_path / "local"

    replace_calls = []
    real_replace = os.replace

    def spy_replace(src, dst):
        # Verify temp file is in the same directory and already exists before atomic swap
        assert os.path.dirname(os.path.abspath(src)) == os.path.dirname(os.path.abspath(dst))
        assert os.path.isfile(src)
        replace_calls.append((src, dst))
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", spy_replace)
    try:
        res = ct.watch(
            out=str(out),
            interval=0.01,
            remote_dir="ckpt_pack",
            ckpt_dir="ckpt",
            chunk=16_384,
            workers=2,
            retries=1,
            sleep_fn=lambda _s: None,
        )
    finally:
        srv.shutdown()

    assert res["last_good_step"] == 100
    dest_tar = str(out / "ckpt.tar")
    dest_json = str(out / "ckpt.json")
    # Expect atomic replace for both ckpt.tar and ckpt.json (from temp files)
    tar_replaces = [(s, d) for s, d in replace_calls if d == dest_tar]
    json_replaces = [(s, d) for s, d in replace_calls if d == dest_json]
    assert len(tar_replaces) == 1 and ".tmp." in os.path.basename(tar_replaces[0][0])
    assert len(json_replaces) == 1 and ".tmp." in os.path.basename(json_replaces[0][0])


def test_watch_unreachable_runtime_exits_cleanly_with_last_good_step(tmp_path, monkeypatch, capsys):
    remote = tmp_path / "runtime"
    remote.mkdir()
    _make_ckpt(str(remote), 300, complete=True)
    _write_status(str(remote), phase="train", step=300)

    srv, url = make_server(str(remote), "tok-unreach", on_put=_auto_packer(str(remote)))
    monkeypatch.setenv("COLAB_RUNTIME_URL", url)
    monkeypatch.setenv("COLAB_PROXY_TOKEN", "tok-unreach")
    out = tmp_path / "local"

    polls = [0]

    def sleep_and_kill(_s):
        polls[0] += 1
        if polls[0] == 1:
            # Runtime vanishes after first successful pull
            srv.shutdown()
            srv.server_close()

    res = ct.watch(
        out=str(out),
        interval=0.01,
        remote_dir="ckpt_pack",
        ckpt_dir="ckpt",
        max_failures=3,
        chunk=16_384,
        workers=2,
        retries=1,
        sleep_fn=sleep_and_kill,
    )

    assert res["reason"] == "unreachable"
    assert res["last_good_step"] == 300
    captured = capsys.readouterr()
    assert "last good step: 300" in captured.out
    assert (out / "ckpt.tar").is_file()


def test_connection_info_never_appears_in_output_or_status(tmp_path, monkeypatch, capsys):
    remote = tmp_path / "runtime"
    remote.mkdir()
    _make_ckpt(str(remote), 150, complete=True)
    _write_status(str(remote), phase="train", step=150)

    secret_token = "SUPER-SECRET-PROXY-TOKEN-99887766"
    srv, url = make_server(str(remote), secret_token, on_put=_auto_packer(str(remote)))
    monkeypatch.setenv("COLAB_RUNTIME_URL", url)
    monkeypatch.setenv("COLAB_PROXY_TOKEN", secret_token)
    out = tmp_path / "local"

    step_num = [0]

    def step_sleep(_s):
        step_num[0] += 1
        if step_num[0] == 1:
            # Trigger a checksum mismatch on step 250
            _make_ckpt(str(remote), 250, complete=True)
            ckpt_pack.pack(str(remote / "ckpt"), str(remote / "ckpt_pack"))
            mp = remote / "ckpt_pack" / "ckpt-step-250.json"
            m = json.loads(mp.read_text())
            m["sha256"] = "f" * 64
            mp.write_text(json.dumps(m))
        elif step_num[0] == 2:
            # Kill server to trigger unreachable errors
            srv.shutdown()
            srv.server_close()

    res = ct.watch(
        out=str(out),
        interval=0.01,
        remote_dir="ckpt_pack",
        ckpt_dir="ckpt",
        max_failures=2,
        chunk=16_384,
        workers=2,
        retries=1,
        sleep_fn=step_sleep,
    )
    assert res["reason"] == "unreachable"
    assert res["last_good_step"] == 150

    captured = capsys.readouterr()
    combined = captured.out + captured.err + (out / "ckpt.json").read_text()
    assert secret_token not in combined
    assert url not in combined


def test_time_based_save_callback():
    now = [1000.0]
    cb = train_mod.TimeBasedSaveCallback(interval_minutes=10.0, clock=lambda: now[0])
    ctrl = SimpleNamespace(should_save=False)

    cb.on_train_begin(None, None, ctrl)
    assert ctrl.should_save is False

    # 5 minutes elapsed -> no save yet
    now[0] += 300.0
    cb.on_step_end(None, None, ctrl)
    assert ctrl.should_save is False

    # 10 minutes elapsed -> triggers save
    now[0] += 300.0
    cb.on_step_end(None, None, ctrl)
    assert ctrl.should_save is True

    # Reset flag and simulate on_save callback
    ctrl.should_save = False
    cb.on_save(None, None, ctrl)

    # Another 4 minutes -> step-based save resets the clock
    now[0] += 240.0
    cb.on_save(None, None, ctrl)

    # 8 minutes after that reset -> still no save
    now[0] += 480.0
    cb.on_step_end(None, None, ctrl)
    assert ctrl.should_save is False

    # 2 more minutes (10 total since reset) -> triggers save
    now[0] += 120.0
    cb.on_step_end(None, None, ctrl)
    assert ctrl.should_save is True


def test_time_based_save_callback_disabled_by_default():
    now = [0.0]
    cb = train_mod.TimeBasedSaveCallback(interval_minutes=None, clock=lambda: now[0])
    ctrl = SimpleNamespace(should_save=False)
    cb.on_train_begin(None, None, ctrl)
    now[0] += 99999.0
    cb.on_step_end(None, None, ctrl)
    assert ctrl.should_save is False


def test_ckpt_pack_watch_packs_and_stops_when_done(tmp_path):
    ckpt_dir = tmp_path / "ckpt"
    pack_dir = tmp_path / "ckpt_pack"
    _make_ckpt(str(tmp_path), 100, complete=True)
    _write_status(str(tmp_path), phase="train", step=100)

    calls = [0]

    def fake_sleep(_s):
        calls[0] += 1
        if calls[0] == 1:
            _make_ckpt(str(tmp_path), 200, complete=True)
            _write_status(str(tmp_path), phase="done", finished=True, steps=200)

    ckpt_pack.watch(str(ckpt_dir), str(pack_dir), poll=0.01, sleep_fn=fake_sleep)
    meta = json.loads((pack_dir / "ckpt.json").read_text())
    assert meta["step"] == 200
    assert meta["tar"] == "ckpt-step-200.tar"
    assert (pack_dir / "ckpt-step-100.tar").is_file()
    assert (pack_dir / "ckpt-step-100.json").is_file()
    assert (pack_dir / "ckpt-step-200.tar").is_file()
    assert (pack_dir / "ckpt-step-200.json").is_file()
    assert not (pack_dir / "ckpt.tar").exists()


def test_session1_race_step40_download_unaffected_by_step80_pack(tmp_path, monkeypatch):
    """Regression test: packing step 80 mid-download of step 40 must not corrupt step 40."""
    remote = tmp_path / "runtime"
    remote.mkdir()
    _make_ckpt(str(remote), 40, complete=True, size=60_000)
    meta40 = ckpt_pack.pack(str(remote / "ckpt"), str(remote / "ckpt_pack"))
    assert meta40["tar"] == "ckpt-step-40.tar"
    tar40_path = remote / "ckpt_pack" / "ckpt-step-40.tar"
    tar40_bytes_before = tar40_path.read_bytes()
    tar40_sha_before = meta40["sha256"]

    srv, url = make_server(str(remote), "tok-race")
    monkeypatch.setenv("COLAB_RUNTIME_URL", url)
    monkeypatch.setenv("COLAB_PROXY_TOKEN", "tok-race")

    # Prepare step 80 on disk and pack it after the first chunk of step 40 is fetched
    _make_ckpt(str(remote), 80, complete=True, size=60_000)
    packed_80 = [False]
    real_req_soft = ct._req_soft

    def racing_req_soft(req_url, tok, *args, **kwargs):
        res = real_req_soft(req_url, tok, *args, **kwargs)
        if not packed_80[0] and req_url.endswith("/ckpt-step-40.tar"):
            packed_80[0] = True
            meta80 = ckpt_pack.pack(str(remote / "ckpt"), str(remote / "ckpt_pack"))
            assert meta80["step"] == 80
            assert meta80["tar"] == "ckpt-step-80.tar"
        return res

    monkeypatch.setattr(ct, "_req_soft", racing_req_soft)
    out = tmp_path / "local"
    dest_tar = str(out / "ckpt.tar")
    status_path = str(out / "ckpt.json")

    try:
        saved = ct._download_verified_atomic(
            url, "tok-race", "ckpt_pack", dest_tar, status_path, meta40,
            chunk=16_384, workers=1, retries=1, sleep_fn=lambda _s: None,
        )
    finally:
        srv.shutdown()

    assert packed_80[0] is True
    assert tar40_path.read_bytes() == tar40_bytes_before
    assert ct.sha256_file(str(tar40_path)) == tar40_sha_before
    assert saved["step"] == 40
    assert saved["sha256"] == tar40_sha_before
    assert (out / "ckpt.tar").read_bytes() == tar40_bytes_before


def test_watch_ignores_part_files_and_only_pulls_completed_step_tars(tmp_path, monkeypatch):
    remote = tmp_path / "runtime"
    remote.mkdir()
    _make_ckpt(str(remote), 40, complete=True)
    meta40 = ckpt_pack.pack(str(remote / "ckpt"), str(remote / "ckpt_pack"))
    # Simulate an in-progress step 80 pack (.part files only, no completed ckpt-step-80.tar)
    pack_dir = remote / "ckpt_pack"
    (pack_dir / "ckpt-step-80.tar.part").write_bytes(b"partial-tar-data")
    (pack_dir / "ckpt-step-80.json").write_text(json.dumps({
        "name": "checkpoint-80",
        "step": 80,
        "tar": "ckpt-step-80.tar",
        "bytes": 16,
        "sha256": "a" * 64,
    }))
    _write_status(str(remote), phase="done", finished=True, steps=40)

    srv, url = make_server(str(remote), "tok-part")
    monkeypatch.setenv("COLAB_RUNTIME_URL", url)
    monkeypatch.setenv("COLAB_PROXY_TOKEN", "tok-part")
    out = tmp_path / "local"

    try:
        res = ct.watch(
            out=str(out),
            interval=0.01,
            remote_dir="ckpt_pack",
            ckpt_dir="ckpt",
            chunk=16_384,
            workers=2,
            retries=1,
            sleep_fn=lambda _s: None,
        )
    finally:
        srv.shutdown()

    assert res["reason"] == "done"
    assert res["last_good_step"] == 40
    assert res["sha256"] == meta40["sha256"]
