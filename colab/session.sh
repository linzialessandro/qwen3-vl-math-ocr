#!/bin/bash
# One Colab GPU session, with no Hugging Face token: the data comes from the
# public dataset repo, checkpoints stay on the runtime and are moved to and
# from a local machine with scripts/colab_transfer.py (over the runtime's HTTP
# interface), so nothing secret needs to be on the runtime.
#
# GPU preference order (for the caller launching runtimes; never request paid/on-demand):
#   H100 -> A100 -> G4 -> L4 -> T4  (AI Pro eligible; on FAILED_PRECONDITION fall back to next).
#   L4/H100/A100/G4 are often refused and T4 is the realistic default, but always try better first.
#   `--preset pilot-4b` adapts batch/resolution/precision at runtime to the GPU actually assigned.
#
# CU-clocked session length (hard cap 7.0 CU for the v2 pilot):
#   session_minutes = min(35, remaining_cap_cu / measured_cu_per_hour * 60)
#   Either export DEADLINE_TS directly, or set REMAINING_CU and CU_PER_HOUR (read via
#   `bash colab/bin/colab_usage.sh`) so this script computes DEADLINE_TS automatically.
#
#   export DEADLINE_TS=$(( $(date +%s) + 35*60 ))   # training stops and saves here
#   bash colab/session.sh smoke                      # 30 steps: s/step, memory
#   bash colab/session.sh train                      # background; resumes from /content/ckpt
#   bash colab/session.sh eval                       # predictions on the test sets
#   bash colab/session.sh pilot-smoke                # v2 pilot 4B QLoRA 30-step smoke (prefer inline in session 1)
#   bash colab/session.sh pilot-train                # v2 pilot 4B QLoRA (--preset pilot-4b); resumes from latest ckpt
#   bash colab/session.sh pilot-mid-eval             # optional mid-pilot quick eval (MathWriting n=100, end of session 3)
#   bash colab/session.sh pilot-eval                 # v2 pilot 4B eval on n=250 per source (alias: eval-pilot)
#   bash colab/session.sh pack                       # newest checkpoint -> /content/ckpt_pack
#   bash colab/session.sh unpack                     # /content/ckpt_in (uploaded parts) -> /content/ckpt
#
# Resuming in a new runtime (e.g. pilot session 2 from checkpoint-117, 1,270,620,160 B,
# sha256 b4f0449f7945f3b6e2746f9237baa85f06f272d8a2ac75d7c3916a9d70069338 at ckpt-pilot-box/ckpt.tar):
#   1. Local: python scripts/colab_transfer.py upload --src ckpt-pilot-box/ckpt.tar --remote-dir content/ckpt_in
#      (defaults to 8 workers; do not commit ckpt-pilot-box/ckpt.tar)
#   2. Runtime: CKPT_DIR=/content/ckpt-pilot bash colab/session.sh unpack
#   3. Runtime: REMAINING_CU=<remaining> CU_PER_HOUR=<measured> bash colab/session.sh pilot-train
#      (auto-resumes from checkpoint-117 without repeating examples; mid-session pulls use step-named packs)
# Optional: CKPT_REPO=<user>/<private repo> plus HF_TOKEN also pushes checkpoints to the Hub.
set -euo pipefail
MODE=${1:-train}
DATA_REPO=${DATA_REPO:-linzialessandro/math-ocr-data}
BRANCH=${BRANCH:-main}
cd /content
[ -d qwen3-vl-math-ocr ] || git clone -q --branch "$BRANCH" https://github.com/linzialessandro/qwen3-vl-math-ocr
cd qwen3-vl-math-ocr
if [ ! -f /content/.installed ]; then
  pip install -q -r requirements-gpu.txt > /content/pip.log 2>&1 && touch /content/.installed
fi

HUB=""
[ -n "${CKPT_REPO:-}" ] && HUB="--hub-repo $CKPT_REPO"
MIX="--mix mathwriting=36000 crohme2019=all im2latex=16000"
TRAIN_TARS="mathwriting_train crohme2019_train im2latex_train mathwriting_val crohme2019_val im2latex_val"
TEST_TARS="mathwriting_test crohme2019_test crohme2023_test im2latex_test"

compute_deadline_ts() {
  if [ -n "${DEADLINE_TS:-}" ]; then
    echo "$DEADLINE_TS"
    return 0
  fi
  if [ -n "${REMAINING_CU:-}" ] && [ -n "${CU_PER_HOUR:-}" ]; then
    python3 -c '
import sys, time
rem = float(sys.argv[1])
rate = float(sys.argv[2])
cap_min = float(sys.argv[3])
if rem <= 0 or rate <= 0:
    raise SystemExit("REMAINING_CU and CU_PER_HOUR must be positive")
mins = min(cap_min, (rem / rate) * 60.0)
print(int(time.time() + mins * 60.0))
' "$REMAINING_CU" "$CU_PER_HOUR" "${MAX_SESSION_MINUTES:-35}"
    return 0
  fi
  echo "ERROR: set DEADLINE_TS or both REMAINING_CU and CU_PER_HOUR" >&2
  return 1
}

case "$MODE" in
  smoke)  # 30 steps: measures s/step and VRAM; writes /content/ckpt-smoke/train_metrics.json
    python scripts/hub_data.py pull --dir /content/data --repo "$DATA_REPO" --only $TRAIN_TARS
    python scripts/train.py --data /content/data --out /content/ckpt-smoke --unsloth $MIX \
      --max-steps 30 --save-steps 1000 --eval-steps 1000 > /content/smoke.log 2>&1
    tail -n 3 /content/smoke.log; cat /content/ckpt-smoke/train_metrics.json | head -20 ;;
  train)
    python scripts/hub_data.py pull --dir /content/data --repo "$DATA_REPO" --only $TRAIN_TARS
    nohup python scripts/train.py --data /content/data --out /content/ckpt --unsloth $MIX $HUB \
      --deadline-ts "${DEADLINE_TS:?set DEADLINE_TS}" --max-steps "${MAX_STEPS:-3000}" \
      --save-steps "${SAVE_STEPS:-100}" --eval-steps 500 > /content/train.log 2>&1 &
    echo "TRAIN_STARTED pid $!" ;;
  eval)
    python scripts/hub_data.py pull --dir /content/data --repo "$DATA_REPO" --only $TEST_TARS
    ADAPTER=${ADAPTER:-}
    nohup python scripts/predict.py --data /content/data --out "${PRED_OUT:-/content/pred}" \
      --limit "${EVAL_LIMIT:-1000}" --batch-size "${EVAL_BATCH:-16}" ${ADAPTER:+--adapter $ADAPTER} \
      > /content/eval.log 2>&1 &
    echo "EVAL_STARTED pid $!" ;;
  pilot-smoke)
    python scripts/hub_data.py pull --dir /content/data --repo "$DATA_REPO" --only $TRAIN_TARS
    python scripts/train.py --data /content/data --out /content/ckpt-pilot-smoke \
      --preset pilot-4b --pilot-smoke \
      ${PILOT_MODEL:+--model "$PILOT_MODEL"} \
      ${OOM_FALLBACK:+--oom-fallback} \
      > /content/pilot_smoke.log 2>&1
    tail -n 3 /content/pilot_smoke.log; head -n 20 /content/ckpt-pilot-smoke/train_metrics.json ;;
  pilot-train)
    python scripts/hub_data.py pull --dir /content/data --repo "$DATA_REPO" --only $TRAIN_TARS
    PILOT_DEADLINE="$(compute_deadline_ts)"
    nohup python scripts/train.py --data /content/data --out "${PILOT_OUT:-/content/ckpt-pilot}" \
      --preset pilot-4b $HUB \
      --deadline-ts "$PILOT_DEADLINE" \
      ${PILOT_MODEL:+--model "$PILOT_MODEL"} \
      ${PILOT_MAX_STEPS:+--max-steps "$PILOT_MAX_STEPS"} \
      ${MEASURED_EX_PER_SEC:+--measured-ex-per-sec "$MEASURED_EX_PER_SEC"} \
      ${OOM_FALLBACK:+--oom-fallback} \
      > /content/pilot_train.log 2>&1 &
    echo "PILOT_TRAIN_STARTED pid $! deadline $PILOT_DEADLINE" ;;
  pilot-mid-eval)
    python scripts/hub_data.py pull --dir /content/data --repo "$DATA_REPO" --only mathwriting_test
    ADAPTER=${ADAPTER:-${PILOT_OUT:-/content/ckpt-pilot}/adapter}
    MID_OUT=${MID_PRED_OUT:-/content/pred-pilot-mid}
    python scripts/pilot_gate.py predict --mid-pilot --data /content/data \
      --out "$MID_OUT" \
      --limit "${MID_EVAL_LIMIT:-100}" --batch-size "${EVAL_BATCH:-8}" \
      ${ADAPTER:+--adapter "$ADAPTER"} \
      ${PILOT_MODEL:+--model "$PILOT_MODEL"} \
      ${OOM_FALLBACK:+--oom-fallback} \
      > /content/pilot_mid_eval.log 2>&1
    python scripts/pilot_gate.py score --mid-pilot "$MID_OUT" ;;
  pilot-eval|eval-pilot)
    # SOURCES="mathwriting im2latex" runs only those sources, one at a time, in the given order.
    # Default order starts with MathWriting (the gate set) so a deadline cannot cut it off.
    ADAPTER=${ADAPTER:-${PILOT_OUT:-/content/ckpt-pilot}/adapter}
    if [ ! -d "$ADAPTER" ]; then
      echo "ERROR: adapter not found at '$ADAPTER'; set ADAPTER=/path/to/adapter" >&2
      exit 1
    fi
    python scripts/hub_data.py pull --dir /content/data --repo "$DATA_REPO" --only $TEST_TARS
    nohup python scripts/pilot_gate.py predict --data /content/data \
      --out "${PRED_OUT:-/content/pred-pilot}" \
      --limit "${EVAL_LIMIT:-250}" --batch-size "${EVAL_BATCH:-8}" \
      --adapter "$ADAPTER" \
      ${SOURCES:+--sources $SOURCES} \
      ${PILOT_MODEL:+--model "$PILOT_MODEL"} \
      ${OOM_FALLBACK:+--oom-fallback} \
      > /content/pilot_eval.log 2>&1 &
    echo "PILOT_EVAL_STARTED pid $!" ;;
  pack)   python colab/ckpt_pack.py pack ${CKPT_DIR:+--ckpt "$CKPT_DIR"} ;;
  unpack) python colab/ckpt_pack.py unpack ${CKPT_DIR:+--ckpt "$CKPT_DIR"} ;;
esac
