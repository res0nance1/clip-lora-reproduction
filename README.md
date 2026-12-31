# Reproducing CLIP-LoRA: Low-Rank Few-Shot Adaptation of Vision-Language Models

**Course:** 192.039 Deep Learning for Natural Language Processing, TU Wien, 2026W — Group 13  
**Team:** Dmytro Panychuk, MD Uthba Bin Anowar Binoy, Frederic Lechner  
**Paper:** M. Zanella, I. Ben Ayed. *Low-Rank Few-Shot Adaptation of Vision-Language Models.* CVPRW 2024. [arXiv:2405.18541](https://arxiv.org/abs/2405.18541)  
**Original code:** this repository is a fork of [MaxZanella/CLIP-LoRA](https://github.com/MaxZanella/CLIP-LoRA) (AGPL-3.0). The original README is kept in [`README_original.md`](README_original.md).

## Project goal

1. **Reproduction:** few-shot top-1 accuracy of CLIP-LoRA with CLIP ViT-B/16 on **10 of the paper's 11 datasets** (all except ImageNet, see below), 1 / 4 / 16 shots, 3 seeds — the same protocol as the paper.
2. **Extension:** (a) re-run the paper's ablation (Sec. 6, Fig. 3) on LoRA rank and adapted encoder (vision / text / both) and extend it to 1 and 16 shots; (b) apply CLIP-LoRA to a dataset not used in the paper. *(in progress)*

## Setup

Tested on TU Wien JupyterHub (Python 3.11, PyTorch 2.15 + CUDA 13, NVIDIA T4 / V100).

~~~bash
git clone git@github.com:res0nance1/clip-lora-reproduction.git ~/CLIP-LoRA
cd ~/CLIP-LoRA
bash setup/setup.sh                              # venv + requirements + all 10 datasets into ~/data (~50 GB)
# or only the datasets you need:
DATASETS="eurosat dtd" bash setup/setup.sh
source ~/venvs/cliplora/bin/activate             # in every new terminal
~~~

Available datasets: `eurosat dtd oxford_flowers oxford_pets caltech101 fgvc food101 ucf101 stanford_cars sun397` (all 10 by default, ~50 GB in total, of which SUN397 is ~38 GB).
The script skips datasets that are already downloaded. Exact package versions: [`setup/environment_freeze.txt`](setup/environment_freeze.txt).

## Running the experiments

~~~bash
# all reproduction runs (8 datasets x 3 shot settings x 3 seeds)
nohup ./scripts/run_repro.sh > logs/run_repro.out 2>&1 &

# only some datasets
DATASETS="eurosat dtd" nohup ./scripts/run_repro.sh > logs/run_repro.out 2>&1 &

# single run
python main.py --root_path ~/data --dataset eurosat --shots 4 --seed 1

# collect results into results/repro_results.csv + comparison table
python scripts/parse_results.py
~~~

All runs use the authors' default hyperparameters (`run_utils.py`), which match the paper:
ViT-B/16, LoRA rank r=2, alpha=1, dropout 0.25, LoRA on Q/K/V in both encoders at all layers, lr 2e-4 with cosine schedule, batch size 32, 500 × shots iterations, prompt "a photo of a {class}". Seeds: 1, 2, 3.

## Datasets

Splits are the fixed CoOp splits (`split_zhou_*.json`) used by the paper. Download sources and folder layout: [`setup/setup.sh`](setup/setup.sh).

| Dataset | `--dataset` | Classes | Test images | Size on disk |
|---|---|---|---|---|
| EuroSAT | `eurosat` | 10 | 8,100 | 0.1 GB |
| DTD | 44.50 / 43.6 | 54.10 ± 0.15 / 54.3 | 63.60 ± 0.41 / 63.8 | 71.75 ± 0.74 / 72.0 |
| Flowers102 | 67.40 / 71.4 | 82.26 ± 1.88 / 83.2 | 93.52 ± 0.58 / 93.7 | 97.96 ± 0.08 / 98.0 |
| OxfordPets | 88.23 / 89.1 | 91.97 ± 0.40 / 92.3 | 90.57 ± 0.17 / 91.0 | 92.32 ± 0.75 / 92.4 |
| Caltech101 | 93.31 / 92.9 | 93.87 ± 0.04 / 93.7 | 94.97 ± 0.18 / 95.2 | 96.10 ± 0.25 / 96.4 |
| FGVC Aircraft | 23.85 / 24.7 | 30.25 ± 1.49 / 30.2 | 37.89 ± 1.94 / 37.9 | 55.03 ± 0.29 / 54.7 |
| Food101 | 85.25 / 86.1 | 84.70 ± 0.44 / 84.3 | 82.88 ± 0.39 / 82.7 | 84.24 ± 0.23 / 84.2 |
| UCF101 | 65.19 / 66.7 | 76.09 ± 0.68 / 76.3 | 81.22 ± 1.58 / 81.1 | 86.36 ± 0.44 / 86.7 |
| StanfordCars | 65.51 / 65.3 | 69.81 ± 0.52 / 70.1 | 77.13 ± 0.23 / 77.4 | 86.33 ± 0.00† / 86.3 |
| SUN397 | 62.61 / 62.6 | 70.22 ± 0.05 / 70.4 | 72.79 ± 0.32 / 72.8 | 76.21 ± 0.13 / 76.1 |

### Why 10 of the 11 datasets

The paper evaluates on 11 datasets. We use all of them **except ImageNet**:
- ImageNet (ILSVRC 2012) is ~150 GB and requires registration.
- With 1,000 classes, every training iteration passes 1,000 prompts through the (LoRA-adapted) text encoder, and evaluation uses 50,000 test images, so each run would cost several times more than on the other datasets.

The remaining 10 datasets cover all task types of the paper (generic objects, fine-grained, textures, satellite, scenes, actions), so the reproduction still tests the paper's main claim. The paper's average over 11 datasets is therefore compared with the paper's numbers on the same 10 datasets.

### Differences from the original instructions

- The original Caltech101 URL is dead; we download from CaltechDATA. EuroSAT falls back to Zenodo (`EuroSAT_RGB`) if the DFKI server is down.
- `DATASETS.md` and the code disagree on folder names (`dtd` vs `DTD`, `oxford_flowers` vs `Flower102`, `oxford_pets` vs `OxfordPets`, `caltech-101` vs `Caltech101`). We keep the code unchanged and create symlinks.
- StanfordCars: official Stanford URLs are dead; images taken from an unofficial CoOp-format mirror (huggingface.co/zhengli97/prompt_learning_dataset). We verified that its split file is identical (md5) to the official CoOp split and that all 16,185 files are present.
- SUN397: the Princeton URL returns 404; we use the same Hugging Face mirror (split verified by md5, all 39,700 files present).
- PyTorch 2.15 instead of 2.0.1 — runs without code changes (only deprecation warnings).
- `alpha` is not reported in the paper; we use the code default (1).

## Results

### Reproduction (top-1 accuracy, %, mean ± std over 3 seeds)

*To be filled with `python scripts/parse_results.py`.*

| Dataset | Zero-shot (ours / paper) | 1-shot (ours / paper) | 4-shot (ours / paper) | 16-shot (ours / paper) |
|---|---|---|---|---|
| EuroSAT | 42.22 / 47.5 | 71.18 ± 7.36 / 72.3 | 85.11 ± 1.83 / 84.9 | 92.51 ± 1.22 / 92.1 |
| DTD | 44.50 / 43.6 | 54.10 ± 0.15 / 54.3 | 63.60 ± 0.41 / 63.8 | 71.75 ± 0.74 / 72.0 |
| Flowers102 | 67.40 / 71.4 | 82.26 ± 1.88 / 83.2 | 93.52 ± 0.58 / 93.7 | 97.96 ± 0.08 / 98.0 |
| OxfordPets | 88.23 / 89.1 | 91.97 ± 0.40 / 92.3 | 90.57 ± 0.17 / 91.0 | 92.32 ± 0.75 / 92.4 |
| Caltech101 | 93.31 / 92.9 | 93.87 ± 0.04 / 93.7 | 94.97 ± 0.18 / 95.2 | 96.10 ± 0.25 / 96.4 |
| FGVC Aircraft | 23.85 / 24.7 | 30.25 ± 1.49 / 30.2 | 37.89 ± 1.94 / 37.9 | 55.03 ± 0.29 / 54.7 |
| Food101 | 85.25 / 86.1 | 84.70 ± 0.44 / 84.3 | 82.88 ± 0.39 / 82.7 | 84.24 ± 0.23 / 84.2 |
| UCF101 | 65.19 / 66.7 | 76.09 ± 0.68 / 76.3 | 81.22 ± 1.58 / 81.1 | 86.36 ± 0.44 / 86.7 |
| StanfordCars | 65.51 / 65.3 | 69.81 ± 0.52 / 70.1 | 77.13 ± 0.23 / 77.4 | 86.33 ± 0.00† / 86.3 |
| SUN397 | 62.61 / 62.6 | 70.22 ± 0.05 / 70.4 | 72.79 ± 0.32 / 72.8 | 76.21 ± 0.13 / 76.1 |
| **Average (10 datasets)** | **63.79 / 64.99** | **72.44 / 72.71** | **77.97 / 78.05** | **83.88 / 83.89** |
| *ImageNet (not run)* | – / 66.7 | – / 70.4 | – / 71.4 | – / 73.6 |

Paper numbers: Table 2 of the paper (ViT-B/16).

† StanfordCars 16-shot: all three seeds give exactly 86.33% (6,942 / 8,041 correct). The training curves differ between seeds (different few-shot samples), so this is a coincidence, not a seeding bug; an extra control run with seed 4 (`logs/checks/stanford_cars_16s_s4.log`) gives 85.64%, confirming that seeds change the result. The main table keeps seeds 1-3, as in the paper.



### Extension

#### A. Re-run of the paper's ablation (Sec. 6, Fig. 3): 4-shot, 3 seeds

Same setting as the paper (4-shot, 3 seeds) on EuroSAT and StanfordCars, as in the paper, and SUN397 as a replacement for ImageNet (large and diverse, 397 classes). Baseline = paper default (both encoders, all layers, r=2, q,k,v), taken from our reproduction runs. Top-1 accuracy, mean ± std.

| Axis | Config | EuroSAT | StanfordCars | SUN397 |
|---|---|---|---|---|
| — | **baseline** (both, all, r=2, qkv) | **85.11 ± 1.83** | **77.13 ± 0.23** | **72.79 ± 0.32** |
| Encoder | vision only | 86.69 ± 1.84 | 72.26 ± 0.42 | 70.26 ± 0.21 |
| | text only | 76.83 ± 1.22 | 75.55 ± 0.57 | 72.44 ± 0.39 |
| Rank (qkv) | r=1 | 85.05 ± 3.11 | 76.97 ± 0.28 | 72.83 ± 0.42 |
| | r=4 | 84.65 ± 2.42 | 77.39 ± 0.08 | 72.52 ± 0.43 |
| | r=8 | 84.69 ± 2.22 | 77.38 ± 0.43 | 72.24 ± 0.13 |
| | r=16 | 84.70 ± 1.74 | 77.06 ± 0.49 | 72.45 ± 0.52 |
| Matrices (r=2) | q | 85.37 ± 1.57 | 75.00 ± 0.51 | 72.80 ± 0.30 |
| | k | 85.21 ± 1.11 | 74.44 ± 0.27 | 72.50 ± 0.17 |
| | v | 84.79 ± 1.98 | 76.02 ± 0.25 | 72.76 ± 0.21 |
| | o | 83.99 ± 1.48 | 76.05 ± 0.31 | 72.33 ± 0.14 |
| | q,k | 85.58 ± 1.52 | 76.19 ± 0.45 | 73.09 ± 0.42 |
| | q,k,v,o | 84.69 ± 3.25 | 76.94 ± 0.22 | 72.41 ± 0.50 |
| Matrices (r=16) | q | 84.99 ± 2.19 | 76.43 ± 0.45 | 72.66 ± 0.46 |
| | k | 85.28 ± 0.62 | 76.82 ± 0.46 | 73.27 ± 0.35 |
| | v | 84.15 ± 2.17 | 77.38 ± 0.15 | 72.36 ± 0.21 |
| | o | 84.01 ± 1.12 | 77.45 ± 0.27 | 72.07 ± 0.17 |
| | q,k | 83.88 ± 1.63 | 77.09 ± 0.32 | 72.67 ± 0.51 |
| | q,k,v,o | 85.81 ± 2.43 | 76.99 ± 0.80 | 72.00 ± 0.25 |
| Layers | upper half | 82.71 ± 2.16 | 75.97 ± 0.26 | 72.44 ± 0.28 |
| | lower half | 84.90 ± 2.02 | 76.07 ± 0.45 | 72.75 ± 0.22 |

On EuroSAT the seed std is large (1.5–3), so only large differences are meaningful; on StanfordCars and SUN397 it is small (0.1–0.5).

**Comparison with the paper's findings:**
- **Encoders — reproduced.** Both encoders are best on average; on EuroSAT vision-only is slightly better (as stated in the paper). The more important encoder depends on the dataset: on EuroSAT the vision encoder matters more (text-only −8.3), on StanfordCars and SUN397 the text encoder matters more (vision-only −4.9 and −2.5).
- **Layers — reproduced.** All layers is best or equal to the lower half on all three datasets; no clear winner between upper and lower half.
- **Rank — partly reproduced.** On SUN397 (our ImageNet replacement) accuracy slowly decreases with rank (72.83 at r=1 → 72.24 at r=8), the trend the paper reports for ImageNet. On StanfordCars, where the paper also reports it, and on EuroSAT, rank 1–16 changes accuracy by less than 0.5. A possible factor is the LoRA scaling α/r with fixed α=1: a higher rank also scales the update down.
- **Matrices — partly reproduced.** Among *single* matrices, v and o are best on StanfordCars (as in the paper), but not on SUN397, where o is the worst single matrix and q,k is the best configuration overall. Adapting q,k,v together is better than v or o alone on all three datasets, which explains extension C. More matrices at high rank (q,k,v,o with r=16) is among the worst settings on SUN397, consistent with the paper.

**Overall:** the default configuration is the best or within ~0.5 points of the best on all three datasets; rank and matrix choice change accuracy by less than 1 point, only the encoder choice has a large effect. This supports the paper's claim that one fixed configuration works well, while the paper's specific recommendations (v,o; lower rank) hold only on some datasets.

Script: `scripts/run_ablation_A.sh`, logs: `logs/ablation/A/`.

#### B. Does the ablation depend on the number of shots? Encoder and rank on 1 / 4 / 16 shots

The paper's ablation uses only 4 shots. We repeat the two axes with the largest (encoder) and the most debated (rank) effect at 1 and 16 shots on the same three datasets (3 seeds; 4-shot numbers from A; baseline = our reproduction). Mean accuracy; std in the logs.

| Config | EuroSAT 1 | EuroSAT 4 | EuroSAT 16 | Cars 1 | Cars 4 | Cars 16 | SUN397 1 | SUN397 4 | SUN397 16 |
|---|---|---|---|---|---|---|---|---|---|
| **baseline** (both, r=2) | **71.18** | **85.11** | **92.51** | **69.81** | **77.13** | **86.33** | **70.22** | **72.79** | **76.21** |
| vision only | 71.68 | 86.69 | 92.73 | 67.50 | 72.26 | 80.37 | 67.86 | 70.26 | 73.78 |
| text only | 55.33 | 76.83 | 87.46 | 69.52 | 75.55 | 82.80 | 70.18 | 72.44 | 75.60 |
| r=1 | 71.80 | 85.05 | 92.22 | 69.79 | 76.97 | 85.30 | 70.35 | 72.83 | 76.06 |
| r=4 | 71.99 | 84.65 | 92.60 | 70.44 | 77.39 | 86.74 | 70.12 | 72.52 | 76.01 |
| r=8 | 72.59 | 84.69 | 92.54 | 70.24 | 77.38 | 87.13 | 70.02 | 72.24 | 75.73 |
| r=16 | 71.55 | 84.70 | 92.61 | 70.27 | 77.06 | 87.15 | 69.74 | 72.45 | 75.35 |

EuroSAT 1-shot has a very large seed std (3–9), so its differences are not meaningful except for text-only.

**Findings:**
- **Encoders:** "both encoders" stays the best choice for StanfordCars and SUN397 at every number of shots, and on StanfordCars adapting both becomes *more* important with more data (vision-only: −2.3 → −4.9 → −6.0; text-only: −0.3 → −1.6 → −3.5). On EuroSAT vision-only is as good as or better than both at all shots (as the paper says), and the cost of not adapting the vision encoder shrinks with more data (−15.9 → −8.3 → −5.1).
- **Rank:** the best rank depends on the dataset *and* on the number of shots. On StanfordCars a higher rank **helps at 16 shots** (r=8/16: +0.8 over r=2), the opposite of the paper's 4-shot observation that a high rank hurts on StanfordCars; at 4 shots rank barely matters. On SUN397 a lower rank is slightly better at every number of shots (r=16: −0.5 to −0.9), the trend the paper reports for ImageNet. On EuroSAT rank has no effect.
- **Conclusion:** the paper's ablation at a single number of shots does not transfer to other shot settings. The fixed r=2 is a good compromise, but with more data on fine-grained datasets a larger rank would be better.

Script: `scripts/run_ablation_A.sh` with `K=1` / `K=16` and `ONLY="enc-vision enc-text r1 r4 r8 r16"`, logs: `logs/ablation/A/*_1s_*`, `*_16s_*`.

#### D. Regularization on the datasets where CLIP-LoRA underperforms (4-shot, 3 seeds)

The paper notes that CLIP-LoRA underperforms on Food101 and OxfordPets and attributes this to the lack of explicit regularization. We reproduced the issue (Food101: all few-shot results below zero-shot; OxfordPets: 4-shot below 1-shot) and test stronger regularization through existing arguments only: dropout before LoRA, fewer iterations, lower learning rate. DTD (where LoRA helps a lot) is a control.

| Config | Food101 | OxfordPets | DTD (control) |
|---|---|---|---|
| zero-shot CLIP | 85.25 | 88.23 | 44.50 |
| **baseline** (dropout 0.25, 500×K iters, lr 2e-4) | **82.88 ± 0.39** | **90.57 ± 0.17** | **63.60 ± 0.41** |
| dropout 0.5 | 83.31 ± 0.31 | 91.02 ± 0.20 | 63.28 ± 0.59 |
| dropout 0.75 | 83.85 ± 0.32 | 92.01 ± 0.25 | 63.71 ± 0.60 |
| 250×K iters | 84.68 ± 0.20 | 92.51 ± 0.48 | 63.45 ± 0.36 |
| 100×K iters | **86.34 ± 0.28** | **93.24 ± 0.65** | 64.05 ± 0.83 |
| lr 1e-4 | 84.51 ± 0.26 | 92.48 ± 0.37 | 63.67 ± 0.48 |
| lr 5e-5 | 85.78 ± 0.39 | 93.09 ± 0.64 | 63.71 ± 1.12 |

**Findings:**
- The paper's explanation is supported: stronger regularization fixes both problem datasets. With 100×K iterations Food101 improves by +3.5 and is now above zero-shot (+1.1); OxfordPets improves by +2.7.
- On the control dataset DTD no setting hurts (all within seed noise).
- Explicit regularization (dropout) helps only a little; training *less* (fewer iterations or a lower learning rate) helps most. Our interpretation: the less LoRA moves CLIP away from its pre-trained weights, the more of CLIP's general knowledge is kept — this matters most where zero-shot CLIP is already strong.
- On these three datasets a 5× shorter schedule is better or equal — but D2 below shows that this does **not** generalize to the other datasets.

**Caveat:** configurations were compared on the test set (no validation-based selection), so the gains are optimistic; only 4-shot and three datasets were tested.

Script: `scripts/run_ablation_D.sh`, logs: `logs/ablation/D/`.

#### D2. Does the shorter schedule generalize? 100×K iterations on all 10 datasets (1 / 4 / 16 shots, 3 seeds)

Δ = 100×K minus our 500×K reproduction (paper default). Mean over 3 seeds.

| Dataset | Zero-shot | 1-shot 500×K | 1-shot 100×K | Δ | 4-shot 500×K | 4-shot 100×K | Δ | 16-shot 500×K | 16-shot 100×K | Δ |
|---|---|---|---|---|---|---|---|---|---|---|
| EuroSAT | 42.22 | 71.18 | 70.54 | −0.64 | 85.11 | 85.54 | +0.43 | 92.51 | 92.54 | +0.03 |
| DTD | 44.50 | 54.10 | 52.05 | −2.05 | 63.60 | 64.05 | +0.45 | 71.75 | 72.77 | +1.02 |
| Caltech101 | 93.31 | 93.87 | 93.93 | +0.06 | 94.97 | 95.16 | +0.19 | 96.10 | 96.11 | +0.00 |
| UCF101 | 65.19 | 76.09 | 70.29 | −5.80 | 81.22 | 79.73 | −1.49 | 86.36 | 85.76 | −0.60 |
| Flowers102 | 67.40 | 82.26 | 72.68 | −9.58 | 93.52 | 88.86 | −4.66 | 97.96 | 96.89 | −1.07 |
| OxfordPets | 88.23 | 91.97 | 91.90 | −0.07 | 90.57 | 93.24 | +2.67 | 92.32 | 94.28 | +1.95 |
| FGVC Aircraft | 23.85 | 30.25 | 27.34 | −2.91 | 37.89 | 35.06 | −2.83 | 55.03 | 48.10 | −6.93 |
| StanfordCars | 65.51 | 69.81 | 67.07 | −2.74 | 77.13 | 72.11 | −5.02 | 86.33 | 80.75 | −5.58 |
| Food101 | 85.25 | 84.70 | 86.27 | +1.57 | 82.88 | 86.34 | +3.47 | 84.24 | 86.93 | +2.69 |
| SUN397 | 62.61 | 70.22 | 67.38 | −2.84 | 72.79 | 71.45 | −1.34 | 76.21 | 75.68 | −0.53 |
| **Average** | | **72.44** | **69.94** | **−2.50** | **77.97** | **77.15** | **−0.81** | **83.88** | **82.98** | **−0.90** |

**Findings:**
- The shorter schedule is **worse on average for every number of shots**; the paper's fixed 500×K schedule is the better compromise across datasets.
- The loss is largest at 1 shot (−2.50), where 100×K means only 100 iterations: under-training dominates over over-fitting (e.g. Flowers102 drops to 72.7, much closer to zero-shot than to the default 1-shot result).
- The effect is strongly dataset-dependent (up to ±10 points). Food101 is the only dataset where the short schedule helps for all shots (+1.6 / +3.5 / +2.7); OxfordPets gains at 4 and 16 shots. Both are domains that zero-shot CLIP already handles well. Fine-grained datasets where LoRA has to learn a lot (Flowers102, StanfordCars, FGVC Aircraft) lose the most.
- A second factor: the number of iterations does not depend on the number of classes, so a short schedule still gives many passes over each image for EuroSAT (10 classes) but very few for StanfordCars (196 classes).
- Side observation: on EuroSAT 1-shot the short schedule reduces the seed std from 7.35 to 2.57.
- Lesson: the conclusion from extension D (3 datasets, 4-shot) did not generalize; only the evaluation on all 10 datasets and all shot settings revealed the trade-off. The paper's explanation for Food101/OxfordPets (missing regularization) is supported, but the fix is dataset-specific — fixed hyperparameters come at a cost on individual datasets.
- Possible future work: define the schedule in epochs instead of iterations, or select the training length on the validation set.

Script: `scripts/run_ablation_D2.sh` (`SHOTS="1 4 16"`), logs: `logs/ablation/D2/`.

#### C. LoRA on value + output instead of query + key + value (1 / 4 / 16 shots, 3 seeds)

The paper's ablation (Sec. 6, Fig. 3; ImageNet, StanfordCars, EuroSAT, 4-shot) recommends adapting the value and output matrices, but the main results (Table 2) use query, key and value. We ran W_v + W_o (`--params v o`, everything else unchanged: r=2, all layers, both encoders) on all 10 datasets and compare with our own q,k,v reproduction runs (same code, GPU and seeds).

| Dataset | 1-shot qkv | 1-shot vo | Δ | 4-shot qkv | 4-shot vo | Δ | 16-shot qkv | 16-shot vo | Δ |
|---|---|---|---|---|---|---|---|---|---|
| EuroSAT | 71.18 | 69.22 | −1.96 | 85.11 | 83.79 | −1.32 | 92.51 | 92.13 | −0.38 |
| DTD | 54.10 | 53.45 | −0.65 | 63.60 | 63.65 | +0.06 | 71.75 | 72.04 | +0.29 |
| Caltech101 | 93.87 | 93.62 | −0.25 | 94.97 | 94.93 | −0.04 | 96.10 | 96.32 | +0.22 |
| UCF101 | 76.09 | 76.23 | +0.14 | 81.22 | 80.28 | −0.94 | 86.36 | 85.82 | −0.54 |
| Flowers102 | 82.26 | 83.04 | +0.79 | 93.52 | 93.83 | +0.31 | 97.96 | 97.96 | +0.00 |
| OxfordPets | 91.97 | 91.25 | −0.72 | 90.57 | 90.56 | −0.01 | 92.32 | 92.50 | +0.18 |
| FGVC Aircraft | 30.25 | 29.56 | −0.69 | 37.89 | 37.03 | −0.86 | 55.03 | 54.37 | −0.66 |
| StanfordCars | 69.81 | 69.59 | −0.22 | 77.13 | 76.80 | −0.32 | 86.33 | 86.21 | −0.12 |
| Food101 | 84.70 | 84.30 | −0.40 | 82.88 | 82.23 | −0.65 | 84.24 | 84.19 | −0.05 |
| SUN397 | 70.22 | 69.19 | −1.03 | 72.79 | 72.18 | −0.61 | 76.21 | 76.00 | −0.20 |
| **Average** | **72.44** | **71.95** | **−0.50** | **77.97** | **77.53** | **−0.44** | **83.88** | **83.76** | **−0.13** |

Mean over 3 seeds; per-seed std is in the logs and in `scripts/parse_results.py` output.

**Findings:**
- v,o is worse than q,k,v on average for every number of shots, including EuroSAT and StanfordCars from the paper's own ablation. The q,k,v configuration used for the paper's main results is the better default.
- The gap shrinks with more data (−0.50 → −0.44 → −0.13): with 16 shots the choice of matrices is within seed noise. With very few examples, adapting query and key (i.e. where attention looks) seems to matter more.
- Together with A: the paper's "v and o are the best matrices" holds when comparing *single* matrices, not for v,o versus q,k,v. Note that v,o has 2/3 of the LoRA parameters of q,k,v.

Script: `scripts/run_ablation_vo.sh` (`SHOTS="1 4 16"`), logs: `logs/ablation/vo/`.

## Repository structure

~~~
setup/      setup.sh (env + data), environment_freeze.txt
scripts/    run_repro.sh, parse_results.py
logs/       raw logs, one file per run: <dataset>_<shots>s_s<seed>.log
results/    repro_results.csv
clip/, datasets/, loralib/, main.py, lora.py, utils.py, run_utils.py   # original CLIP-LoRA code
~~~

## Contributions

- **Dmytro Panychuk:** environment setup, data pipeline, repository; reproduction runs; extension experiments; analysis and presentation.
- **MD Uthba Bin Anowar Binoy:** reproduction runs; extension experiments; analysis and presentation.
- **Frederic Lechner:** reproduction runs; extension experiments; analysis and presentation.

## Acknowledgements

Code by Maxime Zanella and Ismail Ben Ayed ([CLIP-LoRA](https://github.com/MaxZanella/CLIP-LoRA)), built on [CoOp](https://github.com/KaiyangZhou/CoOp) and [Tip-Adapter](https://github.com/gaopengcuhk/Tip-Adapter).
