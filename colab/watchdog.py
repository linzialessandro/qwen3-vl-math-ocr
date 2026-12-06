"""Run inside the Colab kernel (execute_code), not in a subprocess.

A hard stop for the session: after CAP_SECONDS the runtime unassigns itself,
so a lost MCP login cannot leave a GPU running. Training stops earlier on
--deadline-ts and pushes its checkpoint; this is the backstop.

    CAP_SECONDS = 55 * 60
    exec(open("/content/qwen3-vl-math-ocr/colab/watchdog.py").read())
"""
import threading
import time


def _unassign():
    try:
        from google.colab import runtime
        print("watchdog: cap reached, unassigning runtime", flush=True)
        runtime.unassign()
    except Exception as e:  # not on Colab, or the API changed: the MCP delete_runtime remains the rule
        print("watchdog failed:", repr(e), flush=True)


_t = threading.Timer(CAP_SECONDS, _unassign)  # noqa: F821 (set by the caller)
_t.daemon = True
_t.start()
print(f"watchdog armed: unassign at {time.strftime('%H:%M:%S', time.gmtime(time.time() + CAP_SECONDS))} UTC")
