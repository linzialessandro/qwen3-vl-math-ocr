#!/bin/bash
# Read before/after Colab compute-unit (CU) balance and burn rate via `colab usage`.
# Prints only ledger-safe fields (balance, rate, CU, GPU/plan) and strips any
# tokens, credentials, config paths, account IDs, or email addresses.
#
# Usage:
#   bash colab/bin/colab_usage.sh
set -euo pipefail

if ! command -v colab >/dev/null 2>&1; then
  echo "ERROR: 'colab' CLI not found on PATH (expected e.g. ~/.local/bin/colab)." >&2
  exit 1
fi

RAW_OUT="$(colab usage 2>&1)" || {
  echo "ERROR: 'colab usage' failed." >&2
  exit 1
}

printf '%s\n' "$RAW_OUT" | python3 -c '
import json, re, sys

text = sys.stdin.read().strip()
if not text:
    sys.exit(0)

SECRET_RE = re.compile(
    r"(token|secret|credential|password|oauth|bearer|ya29\.|account[_\s-]*id|user[_\s-]*id|email|@|/.config/|/home/|~/|\bapi[_-]?key\b)",
    re.IGNORECASE,
)
LEDGER_KEY_RE = re.compile(
    r"(balance|rate|cu|compute.?unit|burn|remaining|limit|quota|gpu|tier|plan|used|available)",
    re.IGNORECASE,
)

def emit_safe_json(obj, prefix=""):
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            if SECRET_RE.search(key):
                continue
            if isinstance(v, (dict, list)):
                out.extend(emit_safe_json(v, key))
            else:
                val = str(v)
                if SECRET_RE.search(val):
                    continue
                if LEDGER_KEY_RE.search(key) or LEDGER_KEY_RE.search(val):
                    out.append(f"{key}: {val}")
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            out.extend(emit_safe_json(item, f"{prefix}[{i}]"))
    return out

try:
    parsed = json.loads(text)
except Exception:
    parsed = None

if parsed is not None:
    lines = emit_safe_json(parsed)
    for line in lines:
        print(line)
    sys.exit(0)

safe_lines = []
ledger_lines = []
for raw in text.splitlines():
    line = raw.strip()
    if not line or SECRET_RE.search(line):
        continue
    safe_lines.append(line)
    if LEDGER_KEY_RE.search(line):
        ledger_lines.append(line)

for line in (ledger_lines or safe_lines):
    print(line)
'
