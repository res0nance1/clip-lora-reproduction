#!/bin/bash
# Extension D: does stronger regularization fix the datasets where CLIP-LoRA underperforms
# (Food101: below zero-shot; OxfordPets: 4-shot below 1-shot)? DTD = control (LoRA helps a lot there).
# 4-shot, 3 seeds; baseline (dropout 0.25, n_iters 500, lr 2e-4) = our reproduction logs.
source ~/venvs/cliplora/bin/activate
cd ~/CLIP-LoRA
OUT=logs/ablation/D
mkdir -p $OUT
DATASETS="${DATASETS:-food101 oxford_pets dtd}"
K=4
CONFIGS=(
  "drop-0.5|--dropout_rate 0.5"
  "iters-250|--n_iters 250"
  "lr-1e-4|--lr 1e-4"
  "drop-0.75|--dropout_rate 0.75"
  "iters-100|--n_iters 100"
  "lr-5e-5|--lr 5e-5"
)
for c in "${CONFIGS[@]}"; do
 TAG="${c%%|*}"; ARGS="${c#*|}"
 for d in $DATASETS; do
  for s in 1 2 3; do
   LOG=$OUT/${d}_${K}s_s${s}_${TAG}.log
   if grep -q "Final test accuracy" $LOG 2>/dev/null; then echo "skip $LOG"; continue; fi
   echo "$(date '+%F %T') START $d $K-shot seed $s $TAG ($ARGS)"
   python main.py --root_path ~/data --dataset $d --shots $K --seed $s $ARGS > $LOG 2>&1
   echo "$(date '+%F %T') END   $(grep 'Final test accuracy' $LOG)"
  done
 done
done
