#!/bin/bash
# One Colab GPU session, with no Hugging Face token: the data comes from the
# public dataset repo, checkpoints stay on the runtime and are moved to and
# from a local machine with scripts/colab_transfer.py (over the runtime's HTTP
# interface), so nothing secret needs to be on the runtime.
#
#   export DEADLINE_TS=$(( $(date +%s) + 35*60 ))   # training stops and saves here
#   bash colab/session.sh smoke                      # 30 steps: s/step, memory
#   bash colab/session.sh train                      # background; resumes from /content/ckpt
#   bash colab/session.sh eval                       # predictions on the test sets
#   bash colab/session.sh pilot-smoke                # v2 pilot 4B QLoRA 30-step smoke
#   bash colab/session.sh pilot-train                # v2 pilot 4B QLoRA (--preset pilot-4b)
#   bash colab/session.sh pilot-eval                 # v2 pilot 4B eval on n=250 per source (alias: eval-pilot)
#   bash colab/session.sh pack                       # newest checkpoint -> /content/ckpt_pack
#   bash colab/session.sh unpack                     # /content/ckpt_in (uploaded parts) -> /content/ckpt
#
# Resuming in a new runtime: run `unpack` after uploading the checkpoint, then `train`.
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
    nohup python scripts/train.py --data /content/data --out "${PILOT_OUT:-/content/ckpt-pilot}" \
      --preset pilot-4b $HUB \
      --deadline-ts "${DEADLINE_TS:?set DEADLINE_TS}" \
      ${PILOT_MODEL:+--model "$PILOT_MODEL"} \
      ${PILOT_MAX_STEPS:+--max-steps "$PILOT_MAX_STEPS"} \
      ${MEASURED_EX_PER_SEC:+--measured-ex-per-sec "$MEASURED_EX_PER_SEC"} \
      ${OOM_FALLBACK:+--oom-fallback} \
      > /content/pilot_train.log 2>&1 &
    echo "PILOT_TRAIN_STARTED pid $!" ;;
  pilot-eval|eval-pilot)
    python scripts/hub_data.py pull --dir /content/data --repo "$DATA_REPO" --only $TEST_TARS
    ADAPTER=${ADAPTER:-}
    nohup python scripts/pilot_gate.py predict --data /content/data \
      --out "${PRED_OUT:-/content/pred-pilot}" \
      --limit "${EVAL_LIMIT:-250}" --batch-size "${EVAL_BATCH:-8}" \
      ${ADAPTER:+--adapter "$ADAPTER"} \
      ${PILOT_MODEL:+--model "$PILOT_MODEL"} \
      ${OOM_FALLBACK:+--oom-fallback} \
      > /content/pilot_eval.log 2>&1 &
    echo "PILOT_EVAL_STARTED pid $!" ;;
  pack)   python colab/ckpt_pack.py pack ;;
  unpack) python colab/ckpt_pack.py unpack ;;
esac
