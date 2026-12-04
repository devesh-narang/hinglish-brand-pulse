#!/usr/bin/env bash
# Full training run on a laptop CPU (no GPU), as used for the README numbers.
# About 10 samples/s on an i7-13620H, so roughly 5-6 hours end to end.
# On Colab/Kaggle use notebooks/train_colab_kaggle.ipynb instead.
#
# Expects converted encoders in $HFM/<name>/ (see scripts/fetch_models.py).
# Run ONE copy at a time: on Windows, killing this shell does not kill the
# python child it started; stop that process too.
set -u
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_SYMLINKS_WARNING=1
PY="${PY:-/d/Dell/Dev/venvs/brandpulse/Scripts/python.exe}"
HFM="${HFM:-D:/Dell/Dev/hf-models}"
mkdir -p logs
step() { echo "[$(date +%H:%M:%S)] $*"; }
train() {  # tag model lr extra...
  local tag=$1 model=$2 lr=$3; shift 3
  if [ -f "reports/results/${tag}_test.json" ]; then step "skip $tag (done)"; return; fi
  step "train $tag"
  $PY -m brandpulse.train_transformer --model "$HFM/$model" --tag "$tag" --epochs 3 --lr "$lr" --save-model "$@" \
      > "logs/$tag.log" 2>&1 || step "FAILED $tag"
}

train xlmr xlm-roberta-base 2e-5 --resume auto
train hing-roberta hing-roberta 3e-5
train muril muril-base-cased 4e-5

BEST=$($PY - <<'EOF'
import json, glob
best = max((json.load(open(p)) for p in glob.glob("reports/results/*_test.json")
            if "dev_macro_f1" in json.load(open(p)) and "nonorm" not in p and "baseline" not in p),
           key=lambda r: r["dev_macro_f1"])
print(best["model"])
EOF
)
step "best on dev: $BEST"
BEST_BASE=$( [ "$BEST" = muril ] && echo muril-base-cased || ([ "$BEST" = xlmr ] && echo xlm-roberta-base || echo hing-roberta) )

step "domain stage 2"; $PY -m brandpulse.domain --transformer "models/sentiment_$BEST" > logs/domain_$BEST.log 2>&1 || step "FAILED domain"
step "aspects"; $PY -m brandpulse.aspects --base "$HFM/$BEST_BASE" --sentiment-base "models/sentiment_$BEST" \
    --zero-shot-model "$HFM/mdeberta-xnli" > logs/aspects.log 2>&1 || step "FAILED aspects"
step "score demo"; $PY -m brandpulse.score > logs/score.log 2>&1 || step "FAILED score"
step "speed"; $PY -m brandpulse.speed --model "models/sentiment_${BEST}_domain" > logs/speed.log 2>&1 || step "FAILED speed"
step "errors"; $PY -m brandpulse.errors --tag "$BEST" > logs/errors.log 2>&1 || step "FAILED errors"
step "ablation"; train "${BEST}_nonorm" "$BEST_BASE" "$( [ "$BEST" = muril ] && echo 4e-5 || ([ "$BEST" = xlmr ] && echo 2e-5 || echo 3e-5))" --no-norm
step done
