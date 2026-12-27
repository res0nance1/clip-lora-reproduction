#!/bin/bash
# Extension D2: is a 5x shorter schedule (100xK instead of 500xK iterations) better on ALL datasets,
# or only where zero-shot CLIP is already strong? 10 datasets, 4 and 16 shots, 3 seeds.
# Baseline (500xK) = our reproduction logs. 4-shot Food101/OxfordPets/DTD copied from extension D.
source ~/venvs/cliplora/bin/activate
cd ~/CLIP-LoRA
OUT=logs/ablation/D2
mkdir -p $OUT
DATASETS="${DATASETS:-eurosat dtd caltech101 ucf101 oxford_flowers oxford_pets fgvc stanford_cars food101 sun397}"
SHOTS="${SHOTS:-4 16}"
for k in $SHOTS; do
 for d in $DATASETS; do
  for s in 1 2 3; do
   LOG=$OUT/${d}_${k}s_s${s}_iters-100.log
   if grep -q "Final test accuracy" $LOG 2>/dev/null; then echo "skip $LOG"; continue; fi
   echo "$(date '+%F %T') START $d $k-shot seed $s iters-100"
   python main.py --root_path ~/data --dataset $d --shots $k --seed $s --n_iters 100 > $LOG 2>&1
   echo "$(date '+%F %T') END   $(grep 'Final test accuracy' $LOG)"
  done
 done
done
