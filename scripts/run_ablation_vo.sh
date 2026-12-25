#!/bin/bash
# Extension C: LoRA on value + output matrices (best in the paper's Sec. 6 ablation)
# instead of query + key + value (used for the paper's main results, Table 2).
# Everything else = paper defaults (r=2, alpha=1, all layers, both encoders).
source ~/venvs/cliplora/bin/activate
cd ~/CLIP-LoRA
OUT=logs/ablation/vo
mkdir -p $OUT
DATASETS="${DATASETS:-eurosat dtd caltech101 ucf101 oxford_flowers oxford_pets fgvc stanford_cars food101 sun397}"
SHOTS="${SHOTS:-4}"
for d in $DATASETS; do
 for k in $SHOTS; do
  for s in 1 2 3; do
   LOG=$OUT/${d}_${k}s_s${s}.log
   if grep -q "Final test accuracy" $LOG 2>/dev/null; then echo "skip $LOG"; continue; fi
   echo "$(date '+%F %T') START $d $k-shot seed $s params=v,o"
   python main.py --root_path ~/data --dataset $d --shots $k --seed $s --params v o > $LOG 2>&1
   echo "$(date '+%F %T') END   $(grep 'Final test accuracy' $LOG)"
  done
 done
done
