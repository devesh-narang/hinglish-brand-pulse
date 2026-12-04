#!/usr/bin/env bash
# Trains the three encoders one after another on CPU. Logs go to logs/.
export HF_HOME="D:/Dell/Dev/hf-cache" PYTHONIOENCODING=utf-8 TOKENIZERS_PARALLELISM=false
PY=/d/Dell/Dev/venvs/brandpulse/Scripts/python.exe
$PY -m brandpulse.train_transformer --model l3cube-pune/hing-roberta --epochs 3 --save-model > logs/hing-roberta.log 2>&1
$PY -m brandpulse.train_transformer --model google/muril-base-cased --epochs 3 --lr 4e-5 --save-model > logs/muril.log 2>&1
$PY -m brandpulse.train_transformer --model FacebookAI/xlm-roberta-base --epochs 3 --lr 2e-5 > logs/xlmr.log 2>&1
