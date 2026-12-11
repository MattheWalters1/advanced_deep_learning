#!/bin/bash
# usage: ./run.sh <run_name> <data_path> [extra flags]
# e.g.   ./run.sh swiglu /data/pile_300k.jsonl --use_swiglu
NAME=$1
DATA=$2
shift 2
cd "$(dirname "$0")"
python newFile.py \
    --model_type gpt2 \
    --device auto \
    --data_path "$DATA" \
    --out_dir runs/$NAME \
    --max_iters 40000 \
    --warmup_iters 800 \
    --learning_rate 1e-4 \
    --min_lr 1e-5 \
    --test_size 2000 \
    --num_workers 8 \
    --eval_every 5000 \
    --ckpt_every 5000 \
    --seed 0 \
    "$@"