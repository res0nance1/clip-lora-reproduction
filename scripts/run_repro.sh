#!/bin/bash
# Reproduction runs: paper hyperparameters (defaults in run_utils.py)
source ~/venvs/cliplora/bin/activate
cd ~/CLIP-LoRA
mkdir -p logs
DATASETS="${DATASETS:-eurosat dtd oxford_flowers oxford_pets caltech101 fgvc food101 ucf101 stanford_cars sun397}"
for d in $DATASETS; do
 for k in 1 4 16; do
  for s in 1 2 3; do
   LOG=logs/${d}_${k}s_s${s}.log
   if grep -q "Final test accuracy" $LOG 2>/dev/null; then echo "skip $LOG"; continue; fi
   echo "$(date '+%F %T') START $d $k-shot seed $s"
   python main.py --root_path ~/data --dataset $d --shots $k --seed $s > $LOG 2>&1
   echo "$(date '+%F %T') END   $(grep 'Final test accuracy' $LOG)"
  done
 done
done
