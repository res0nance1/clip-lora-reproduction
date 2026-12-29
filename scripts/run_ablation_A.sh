#!/bin/bash
# Extension A: re-run of the paper's ablation (Sec. 6, Fig. 3): 4-shot, 3 seeds, EuroSAT + StanfordCars.
# Baseline (both encoders, all layers, r=2, q,k,v) = our reproduction logs in logs/.
# Configs are ordered by priority; the loop goes config -> dataset -> seed.
source ~/venvs/cliplora/bin/activate
cd ~/CLIP-LoRA
OUT=logs/ablation/A
mkdir -p $OUT
DATASETS="${DATASETS:-eurosat stanford_cars}"
K="${K:-4}"
ONLY="${ONLY:-}"   # optional: space-separated list of config tags to run
CONFIGS=(
  "enc-vision|--encoder vision"
  "enc-text|--encoder text"
  "r1|--r 1"
  "r4|--r 4"
  "r8|--r 8"
  "r16|--r 16"
  "m-q_r2|--params q"
  "m-k_r2|--params k"
  "m-v_r2|--params v"
  "m-o_r2|--params o"
  "m-qk_r2|--params q k"
  "m-qkvo_r2|--params q k v o"
  "pos-half-up|--position half-up"
  "pos-half-bottom|--position half-bottom"
  "m-q_r16|--params q --r 16"
  "m-k_r16|--params k --r 16"
  "m-v_r16|--params v --r 16"
  "m-o_r16|--params o --r 16"
  "m-qk_r16|--params q k --r 16"
  "m-qkvo_r16|--params q k v o --r 16"
)
for c in "${CONFIGS[@]}"; do
 TAG="${c%%|*}"; ARGS="${c#*|}"
 if [ -n "$ONLY" ] && [[ " $ONLY " != *" $TAG "* ]]; then continue; fi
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
