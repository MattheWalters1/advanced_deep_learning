#!/bin/bash
DATA=$1
./run.sh base    "$DATA"
./run.sh swiglu  "$DATA" --use_swiglu
./run.sh rotary  "$DATA" --use_rotary
./run.sh warmup  "$DATA" --use_warmup
./run.sh cosine  "$DATA" --use_cosine
./run.sh rmsnorm "$DATA" --use_rmsnorm
./run.sh all     "$DATA" --use_rmsnorm --use_swiglu --use_rotary --use_warmup --use_cosine