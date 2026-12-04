#!/usr/bin/env bash
# Full training run on a laptop CPU (no GPU). Used to produce the numbers in
# the README. On Colab/Kaggle use notebooks/train_colab_kaggle.ipynb instead.
#
# Expects raw model files in $RAW/<name>/ (downloaded with curl, see README)
# and writes converted copies to $HFM/<name>/.
set -u
cd "$(dirname "$0")/.."
export HF_HOME="${HF_HOME:-D:/Dell/Dev/hf-cache}" PYTHONIOENCODING=utf-8 TOKENIZERS_PARALLELISM=false \
       HF_HUB_DISABLE_SYMLINKS_WARNING=1 HF_HUB_DISABLE_XET=1
PY="${PY:-/d/Dell/Dev/venvs/brandpulse/Scripts/python.exe}"
RAW="${RAW:-D:/Dell/Dev/hf-raw}"
HFM="${HFM:-D:/Dell/Dev/hf-models}"
mkdir -p logs

remote_size() { curl -sIL "https://huggingface.co/$1/resolve/main/$2" | grep -i '^content-length' | tail -1 | tr -dc '0-9'; }
wait_for() {  # wait until a local file has the same size as on the Hub
  local want; want=$(remote_size "$1" "$2")
  echo "waiting for $3 ($want bytes)"
  until [ -f "$3" ] && [ "$(stat -c %s "$3")" = "$want" ]; do sleep 20; done
}
step() { echo "[$(date +%H:%M:%S)] $*"; }

wait_for l3cube-pune/hing-roberta pytorch_model.bin "$RAW/hing-roberta/pytorch_model.bin"
step convert; $PY scripts/fetch_models.py "$RAW" "$HFM" > logs/convert.log 2>&1
step "train hing-roberta"; $PY -m brandpulse.train_transformer --model "$HFM/hing-roberta" --tag hing-roberta \
    --epochs 3 --save-model > logs/hing-roberta.log 2>&1
step "domain stage 2"; $PY -m brandpulse.domain --transformer models/sentiment_hing-roberta > logs/domain_hing.log 2>&1
step "aspects"; $PY -m brandpulse.aspects --base "$HFM/hing-roberta" --sentiment-base models/sentiment_hing-roberta \
    --skip-zero-shot > logs/aspects.log 2>&1
step "score demo"; $PY -m brandpulse.score > logs/score.log 2>&1

wait_for google/muril-base-cased pytorch_model.bin "$RAW/muril-base-cased/pytorch_model.bin"
wait_for FacebookAI/xlm-roberta-base model.safetensors "$RAW/xlm-roberta-base/model.safetensors"
step convert; $PY scripts/fetch_models.py "$RAW" "$HFM" >> logs/convert.log 2>&1
step "train muril"; $PY -m brandpulse.train_transformer --model "$HFM/muril-base-cased" --tag muril \
    --epochs 3 --lr 4e-5 > logs/muril.log 2>&1
step "train xlmr"; $PY -m brandpulse.train_transformer --model "$HFM/xlm-roberta-base" --tag xlmr \
    --epochs 3 --lr 2e-5 > logs/xlmr.log 2>&1
step "ablation: hing-roberta without normalization"; $PY -m brandpulse.train_transformer \
    --model "$HFM/hing-roberta" --tag hing-roberta_nonorm --no-norm --epochs 3 > logs/hing-roberta_nonorm.log 2>&1
step done
