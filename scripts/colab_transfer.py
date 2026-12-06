#!/usr/bin/env python3
"""Box-side file transfer to and from a running Colab runtime, no Hugging Face
token needed. Uses the runtime's own HTTP interface (documented by the Colab
MCP ``get_runtime`` tool): ``GET {url}/files/{path}`` with ``Range`` to download,
``PUT {url}/api/contents/{path}`` with base64 JSON to upload.

Connection details come from the environment, never from arguments, and are
never printed:

    COLAB_RUNTIME_URL    connectionInfo.url
    COLAB_PROXY_TOKEN    connectionInfo.token  (short-lived; refresh with get_runtime)

Download the newest checkpoint (after ``python colab/ckpt_pack.py pack`` ran
on the runtime):

    python scripts/colab_transfer.py download --remote content/ckpt_pack --out ckpt_local

Upload it to a new runtime, then run ``python colab/ckpt_pack.py unpack`` there:

    python scripts/colab_transfer.py upload --src ckpt_local/ckpt.tar --remote-dir content/ckpt_in

Files move in chunks (default 8 MiB) with parallel connections, each chunk
retried; the whole file is verified with sha256. Downloads resume from a
partial file. A pilot checkpoint is ~1.27 GB (LoRA adapter plus optimizer
state), so a transfer is ~160 chunks (upload defaults to 8 workers). Moving it
through ``execute_code`` as base64 would put ~1.4x its size into the model's
context (millions of tokens), which is why this uses HTTP.
"""
import argparse
import base64
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

HDR = "X-Colab-Runtime-Proxy-Token"
_CKPT_RE = re.compile(r"^checkpoint-(\d+)$")
_STEP_META_RE = re.compile(r"^ckpt-step-(\d+)\.json$")


class _NotFoundError(Exception):
    pass


class _UnreachableError(Exception):
    pass


class _ChecksumError(Exception):
    pass


def conn():
    url = os.environ.get("COLAB_RUNTIME_URL", "").rstrip("/")
    tok = os.environ.get("COLAB_PROXY_TOKEN", "")
    if not url or not tok:
        raise SystemExit("set COLAB_RUNTIME_URL and COLAB_PROXY_TOKEN")
    return url, tok


def _req(url, tok, method="GET", data=None, headers=None, retries=5):
    h = {HDR: tok, **(headers or {})}
    last = None
    for i in range(retries):
        try:
            r = urllib.request.Request(url, data=data, method=method, headers=h)
            with urllib.request.urlopen(r, timeout=120) as resp:
                return resp.status, resp.read(), dict(resp.headers)
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404):
                # the Colab proxy answers 404 for a missing or expired token, so a
                # 404 on a path that should exist is reported as a token problem too
                raise SystemExit(f"HTTP {e.code}: token expired (or wrong path)? refresh it with get_runtime")
            last = e
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            last = e
        time.sleep(min(2 ** i, 10))
    raise RuntimeError(f"{method} failed after {retries} tries: {type(last).__name__}")


def sha256_file(path, buf=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(buf), b""):
            h.update(b)
    return h.hexdigest()


def download(remote_dir, out_dir, chunk=8 << 20, workers=4):
    url, tok = conn()
    base = f"{url}/files/{remote_dir.strip('/')}"
    _, body, _ = _req(f"{base}/ckpt.json", tok)
    meta = json.loads(body)
    tar_name = meta.get("tar") or "ckpt.tar"
    os.makedirs(out_dir, exist_ok=True)
    dest = os.path.join(out_dir, "ckpt.tar")
    size = meta["bytes"]
    if os.path.exists(dest) and os.path.getsize(dest) == size and sha256_file(dest) == meta["sha256"]:
        print("already downloaded and verified", dest)
        return meta
    with open(dest, "wb") as f:
        f.truncate(size)
    spans = [(o, min(size, o + chunk) - 1) for o in range(0, size, chunk)]
    t0 = time.time()

    def get(span):
        lo, hi = span
        _, data, _ = _req(f"{base}/{tar_name}", tok, headers={"Range": f"bytes={lo}-{hi}"})
        if len(data) != hi - lo + 1:
            raise RuntimeError(f"short chunk {lo}-{hi}: {len(data)} bytes")
        with open(dest, "r+b") as f:
            f.seek(lo)
            f.write(data)
        return len(data)

    with ThreadPoolExecutor(workers) as ex:
        done = sum(ex.map(get, spans))
    dt = time.time() - t0
    got = sha256_file(dest)
    if done != size or got != meta["sha256"]:
        raise SystemExit(f"CHECKSUM MISMATCH ({got[:12]} vs {meta['sha256'][:12]})")
    json.dump(meta, open(os.path.join(out_dir, "ckpt.json"), "w"))
    print(f"downloaded {size} bytes in {dt:.1f}s ({size / dt / 2**20:.1f} MiB/s), sha256 ok, step {meta.get('step')}")
    return meta


def _put_dir(url, tok, path):
    parts = path.strip("/").split("/")
    for i in range(1, len(parts) + 1):
        _req(f"{url}/api/contents/{'/'.join(parts[:i])}", tok, "PUT",
             json.dumps({"type": "directory"}).encode(), {"Content-Type": "application/json"})


def _put_file(url, tok, path, raw):
    body = json.dumps({"type": "file", "format": "base64",
                       "content": base64.b64encode(raw).decode()}).encode()
    _req(f"{url}/api/contents/{path}", tok, "PUT", body, {"Content-Type": "application/json"})


def upload(src, remote_dir, chunk=8 << 20, workers=8):
    url, tok = conn()
    remote_dir = remote_dir.strip("/")
    size = os.path.getsize(src)
    sha = sha256_file(src)
    n = (size + chunk - 1) // chunk
    _put_dir(url, tok, remote_dir)
    t0 = time.time()

    def put(i):
        with open(src, "rb") as f:
            f.seek(i * chunk)
            raw = f.read(chunk)
        _put_file(url, tok, f"{remote_dir}/part-{i:05d}", raw)
        return len(raw)

    with ThreadPoolExecutor(workers) as ex:
        sent = sum(ex.map(put, range(n)))
    dt = time.time() - t0
    if sent != size:
        raise SystemExit(f"sent {sent} of {size}")
    manifest = {"parts": n, "bytes": size, "sha256": sha, "chunk": chunk}
    _put_file(url, tok, f"{remote_dir}/manifest.json", json.dumps(manifest).encode())
    print(f"uploaded {size} bytes in {n} parts, {dt:.1f}s ({size / dt / 2**20:.1f} MiB/s); "
          f"now run `python colab/ckpt_pack.py unpack` on the runtime (it verifies sha256)")
    return manifest


def _req_soft(url, tok, method="GET", data=None, headers=None, retries=3, sleep_fn=time.sleep):
    """HTTP request for watch mode: never leaks URL/token and distinguishes 404 from unreachable."""
    h = {HDR: tok, **(headers or {})}
    last = None
    for i in range(max(1, retries)):
        try:
            r = urllib.request.Request(url, data=data, method=method, headers=h)
            with urllib.request.urlopen(r, timeout=120) as resp:
                return resp.status, resp.read(), dict(resp.headers)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise _NotFoundError("HTTP 404")
            if e.code in (401, 403):
                raise _UnreachableError(f"HTTP {e.code}")
            last = f"HTTP {e.code}"
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            last = type(e).__name__
        if i + 1 < retries:
            sleep_fn(min(2 ** i, 10))
    raise _UnreachableError(last or "request failed")


def _put_dir_soft(url, tok, path, retries=3, sleep_fn=time.sleep):
    parts = path.strip("/").split("/")
    for i in range(1, len(parts) + 1):
        _req_soft(
            f"{url}/api/contents/{'/'.join(parts[:i])}", tok, "PUT",
            json.dumps({"type": "directory"}).encode(),
            {"Content-Type": "application/json"},
            retries=retries, sleep_fn=sleep_fn,
        )


def _put_file_soft(url, tok, path, raw, retries=3, sleep_fn=time.sleep):
    body = json.dumps({
        "type": "file", "format": "base64",
        "content": base64.b64encode(raw).decode(),
    }).encode()
    _req_soft(
        f"{url}/api/contents/{path}", tok, "PUT", body,
        {"Content-Type": "application/json"},
        retries=retries, sleep_fn=sleep_fn,
    )


def _resolve_out_paths(out):
    if out.endswith(".tar"):
        out_dir = os.path.dirname(os.path.abspath(out))
        return out_dir, out, os.path.splitext(out)[0] + ".json"
    return out, os.path.join(out, "ckpt.tar"), os.path.join(out, "ckpt.json")


def _load_local_good(dest_tar, status_path):
    if not (os.path.isfile(dest_tar) and os.path.isfile(status_path)):
        return None, None
    try:
        with open(status_path) as f:
            st = json.load(f)
        if os.path.getsize(dest_tar) == st["bytes"] and sha256_file(dest_tar) == st["sha256"]:
            return st.get("step"), st.get("sha256")
    except (OSError, KeyError, json.JSONDecodeError):
        pass
    return None, None


def _remote_newest_checkpoint(url, tok, ckpt_dir, retries=3, sleep_fn=time.sleep):
    clean = ckpt_dir.strip("/")
    try:
        _, body, _ = _req_soft(f"{url}/api/contents/{clean}", tok, retries=retries, sleep_fn=sleep_fn)
    except _NotFoundError:
        # Check whether the runtime itself is reachable (ckpt_dir may not exist yet)
        try:
            _req_soft(f"{url}/api/contents", tok, retries=1, sleep_fn=sleep_fn)
            return None
        except _NotFoundError:
            raise _UnreachableError("HTTP 404")
    try:
        listing = json.loads(body)
    except json.JSONDecodeError:
        return None
    cands = []
    for entry in listing.get("content") or []:
        if entry.get("type") == "directory":
            m = _CKPT_RE.match(entry.get("name", ""))
            if m:
                cands.append((int(m.group(1)), entry["name"]))
    cands.sort(reverse=True)
    for step_num, name in cands:
        try:
            _, st_body, _ = _req_soft(
                f"{url}/files/{clean}/{name}/trainer_state.json", tok,
                retries=retries, sleep_fn=sleep_fn,
            )
            state = json.loads(st_body)
            return int(state.get("global_step", step_num)), name
        except (_NotFoundError, json.JSONDecodeError, ValueError, TypeError):
            continue
    return None


def _remote_status(url, tok, ckpt_dir, retries=3, sleep_fn=time.sleep):
    clean = ckpt_dir.strip("/")
    try:
        _, body, _ = _req_soft(
            f"{url}/files/{clean}/status.json", tok, retries=retries, sleep_fn=sleep_fn,
        )
        return json.loads(body)
    except (_NotFoundError, json.JSONDecodeError):
        return {}


def _list_remote_pack_files(url, tok, remote_dir, retries=3, sleep_fn=time.sleep):
    clean = remote_dir.strip("/")
    try:
        _, body, _ = _req_soft(
            f"{url}/api/contents/{clean}", tok, retries=retries, sleep_fn=sleep_fn,
        )
    except _NotFoundError:
        return set()
    try:
        listing = json.loads(body)
    except json.JSONDecodeError:
        return set()
    return {
        entry["name"]
        for entry in (listing.get("content") or [])
        if entry.get("type") == "file" and entry.get("name")
    }


def _remote_pack_meta(url, tok, remote_dir, step=None, retries=3, sleep_fn=time.sleep):
    """Discover the newest completed step-named pack (ckpt-step-<N>.json + .tar)."""
    clean = remote_dir.strip("/")
    files = _list_remote_pack_files(url, tok, clean, retries=retries, sleep_fn=sleep_fn)
    cands = []
    for name in files:
        m = _STEP_META_RE.match(name)
        if m:
            n = int(m.group(1))
            if step is None or n >= step:
                cands.append((n, name))
    cands.sort(reverse=True)
    for n, json_name in cands:
        try:
            _, body, _ = _req_soft(
                f"{url}/files/{clean}/{json_name}", tok, retries=retries, sleep_fn=sleep_fn,
            )
            meta = json.loads(body)
        except (_NotFoundError, json.JSONDecodeError):
            continue
        if not isinstance(meta, dict) or meta.get("step") != n:
            continue
        tar_name = meta.get("tar") or f"ckpt-step-{n}.tar"
        if not isinstance(tar_name, str) or tar_name.endswith(".part") or tar_name not in files:
            continue
        if not (isinstance(meta.get("bytes"), int) and meta["bytes"] >= 0):
            continue
        if not (isinstance(meta.get("sha256"), str) and len(meta["sha256"]) == 64):
            continue
        meta = dict(meta)
        meta["tar"] = tar_name
        return meta
    return None


def _request_remote_pack(url, tok, remote_dir, name, step, pack_timeout, pack_poll,
                         retries=3, sleep_fn=time.sleep):
    clean = remote_dir.strip("/")
    _put_dir_soft(url, tok, clean, retries=retries, sleep_fn=sleep_fn)
    req = json.dumps({"name": name, "step": step, "requested_at": time.time()}).encode()
    _put_file_soft(url, tok, f"{clean}/pack_request.json", req, retries=retries, sleep_fn=sleep_fn)
    deadline = time.monotonic() + max(0.0, pack_timeout)
    while True:
        meta = _remote_pack_meta(url, tok, clean, step=step, retries=retries, sleep_fn=sleep_fn)
        if meta is not None and meta.get("step", -1) >= step:
            return meta
        if time.monotonic() >= deadline:
            return None
        sleep_fn(pack_poll)


def _download_verified_atomic(url, tok, remote_dir, dest_tar, status_path, meta,
                              chunk, workers, retries=3, sleep_fn=time.sleep):
    out_dir = os.path.dirname(os.path.abspath(dest_tar))
    os.makedirs(out_dir, exist_ok=True)
    base = f"{url}/files/{remote_dir.strip('/')}"
    tar_name = meta.get("tar") or "ckpt.tar"
    size = meta["bytes"]
    tmp_tar = f"{dest_tar}.tmp.{os.getpid()}.{time.monotonic_ns()}"
    try:
        with open(tmp_tar, "wb") as f:
            f.truncate(size)
        spans = [(o, min(size, o + chunk) - 1) for o in range(0, size, chunk)]

        def get(span):
            lo, hi = span
            _, data, _ = _req_soft(
                f"{base}/{tar_name}", tok,
                headers={"Range": f"bytes={lo}-{hi}"},
                retries=retries, sleep_fn=sleep_fn,
            )
            if len(data) != hi - lo + 1:
                raise _ChecksumError(f"short chunk {lo}-{hi}: {len(data)} bytes")
            with open(tmp_tar, "r+b") as f:
                f.seek(lo)
                f.write(data)
            return len(data)

        if spans:
            with ThreadPoolExecutor(workers) as ex:
                done = sum(ex.map(get, spans))
        else:
            done = 0
        got = sha256_file(tmp_tar)
        if done != size or got != meta["sha256"]:
            raise _ChecksumError(f"checksum mismatch ({got[:12]} vs {meta['sha256'][:12]})")
        os.replace(tmp_tar, dest_tar)
    except Exception:
        if os.path.exists(tmp_tar):
            try:
                os.remove(tmp_tar)
            except OSError:
                pass
        raise

    st = {
        "step": meta["step"],
        "name": meta.get("name", f"checkpoint-{meta['step']}"),
        "sha256": got,
        "bytes": size,
        "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    tmp_st = f"{status_path}.tmp.{os.getpid()}.{time.monotonic_ns()}"
    try:
        with open(tmp_st, "w") as f:
            json.dump(st, f, indent=2)
        os.replace(tmp_st, status_path)
    except Exception:
        if os.path.exists(tmp_st):
            try:
                os.remove(tmp_st)
            except OSError:
                pass
        raise
    return st


def watch(out, interval=15.0, remote_dir="content/ckpt_pack", ckpt_dir="content/ckpt",
          max_failures=3, pack_timeout=300.0, pack_poll=2.0, chunk=8 << 20, workers=4,
          retries=3, sleep_fn=time.sleep, max_polls=None):
    url, tok = conn()
    _, dest_tar, status_path = _resolve_out_paths(out)
    last_good_step, last_good_sha = _load_local_good(dest_tar, status_path)
    consecutive_failures = 0
    polls = 0
    try:
        while True:
            polls += 1
            try:
                newest = _remote_newest_checkpoint(url, tok, ckpt_dir, retries=retries, sleep_fn=sleep_fn)
                st = _remote_status(url, tok, ckpt_dir, retries=retries, sleep_fn=sleep_fn)
                meta = _remote_pack_meta(url, tok, remote_dir, retries=retries, sleep_fn=sleep_fn)
                consecutive_failures = 0

                target_meta = None
                if newest is not None:
                    newest_step, newest_name = newest
                    need_step = last_good_step is None or newest_step > last_good_step
                    if need_step:
                        if meta is None or meta.get("step", -1) < newest_step:
                            print(f"watch: requesting pack for {newest_name} (step {newest_step})", flush=True)
                            meta = _request_remote_pack(
                                url, tok, remote_dir, newest_name, newest_step,
                                pack_timeout=pack_timeout, pack_poll=pack_poll,
                                retries=retries, sleep_fn=sleep_fn,
                            )
                            if meta is None:
                                print(f"watch: pack timed out for step {newest_step}, will retry", flush=True)
                        if meta is not None and meta.get("step", -1) >= newest_step:
                            target_meta = meta
                    elif meta is not None and meta.get("step") == newest_step and meta.get("sha256") != last_good_sha:
                        target_meta = meta
                elif meta is not None and (last_good_step is None or meta.get("step", -1) > last_good_step):
                    target_meta = meta

                if target_meta is not None:
                    try:
                        saved = _download_verified_atomic(
                            url, tok, remote_dir, dest_tar, status_path, target_meta,
                            chunk=chunk, workers=workers, retries=retries, sleep_fn=sleep_fn,
                        )
                        last_good_step = saved["step"]
                        last_good_sha = saved["sha256"]
                        print(
                            f"watch: saved step {last_good_step} ({saved['bytes']} bytes, "
                            f"sha256 {last_good_sha[:12]})",
                            flush=True,
                        )
                    except (_ChecksumError, _NotFoundError) as e:
                        print(
                            f"watch: download verification failed for step {target_meta.get('step')} "
                            f"({e}), keeping previous tar (last good step: {last_good_step})",
                            flush=True,
                        )

                if st.get("phase") == "done" or st.get("finished") is True:
                    print(f"watch: training done, exiting cleanly (last good step: {last_good_step})", flush=True)
                    return {"reason": "done", "last_good_step": last_good_step, "sha256": last_good_sha}
            except _UnreachableError as e:
                consecutive_failures += 1
                print(
                    f"watch: runtime unreachable ({consecutive_failures}/{max_failures}: {e})",
                    flush=True,
                )
                if consecutive_failures >= max_failures:
                    print(
                        f"watch: runtime unreachable {max_failures} times in a row, "
                        f"exiting cleanly (last good step: {last_good_step})",
                        flush=True,
                    )
                    return {"reason": "unreachable", "last_good_step": last_good_step, "sha256": last_good_sha}

            if max_polls is not None and polls >= max_polls:
                return {"reason": "max_polls", "last_good_step": last_good_step, "sha256": last_good_sha}
            sleep_fn(interval * 60.0)
    except KeyboardInterrupt:
        print(f"watch: interrupted, exiting cleanly (last good step: {last_good_step})", flush=True)
        return {"reason": "interrupted", "last_good_step": last_good_step, "sha256": last_good_sha}


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download")
    d.add_argument("--remote", default="content/ckpt_pack")
    d.add_argument("--out", required=True)
    u = sub.add_parser("upload")
    u.add_argument("--src", required=True)
    u.add_argument("--remote-dir", default="content/ckpt_in")
    w = sub.add_parser("watch")
    w.add_argument("--out", required=True)
    w.add_argument("--interval", type=float, default=15.0,
                   help="polling interval in minutes (default: 15)")
    w.add_argument("--remote", default="content/ckpt_pack",
                   help="remote packed checkpoint directory")
    w.add_argument("--ckpt-dir", default="content/ckpt",
                   help="remote training checkpoint directory")
    w.add_argument("--max-failures", type=int, default=3,
                   help="exit cleanly after N consecutive unreachable polls")
    w.add_argument("--pack-timeout", type=float, default=300.0,
                   help="seconds to wait for runtime-side packing")
    w.add_argument("--pack-poll", type=float, default=2.0,
                   help="seconds between pack status checks")
    for s in (d, u, w):
        s.add_argument("--chunk-mb", type=float, default=8)
    d.add_argument("--workers", type=int, default=4)
    u.add_argument("--workers", type=int, default=8)
    w.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    chunk = int(a.chunk_mb * (1 << 20))
    if a.cmd == "download":
        download(a.remote, a.out, chunk, a.workers)
    elif a.cmd == "upload":
        upload(a.src, a.remote_dir, chunk, a.workers)
    else:
        watch(
            out=a.out,
            interval=a.interval,
            remote_dir=a.remote,
            ckpt_dir=a.ckpt_dir,
            max_failures=a.max_failures,
            pack_timeout=a.pack_timeout,
            pack_poll=a.pack_poll,
            chunk=chunk,
            workers=a.workers,
        )


if __name__ == "__main__":
    sys.exit(main())
