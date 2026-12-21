# Reproducing CLIP-LoRA: Low-Rank Few-Shot Adaptation of Vision-Language Models

**Course:** 192.039 Deep Learning for Natural Language Processing, TU Wien, 2026W — Group 13  
**Team:** Dmytro Panychuk, MD Uthba Bin Anowar Binoy, Frederic Lechner  
**Paper:** M. Zanella, I. Ben Ayed. *Low-Rank Few-Shot Adaptation of Vision-Language Models.* CVPRW 2024. [arXiv:2405.18541](https://arxiv.org/abs/2405.18541)  
**Original code:** this repository is a fork of [MaxZanella/CLIP-LoRA](https://github.com/MaxZanella/CLIP-LoRA) (AGPL-3.0). The original README is kept in [`README_original.md`](README_original.md).

## Project goal

1. **Reproduction:** few-shot top-1 accuracy of CLIP-LoRA with CLIP ViT-B/16 on a subset of the paper's 11 datasets (EuroSAT, DTD, Flowers102, OxfordPets, Caltech101, FGVC Aircraft, Food101, UCF101), 1 / 4 / 16 shots, 3 seeds — the same protocol as the paper.
2. **Extension:** (a) re-run the paper's ablation (Sec. 6, Fig. 3) on LoRA rank and adapted encoder (vision / text / both) and extend it to 1 and 16 shots; (b) apply CLIP-LoRA to a dataset not used in the paper. *(in progress)*

## Setup

Tested on TU Wien JupyterHub (Python 3.11, PyTorch 2.15 + CUDA 13, NVIDIA T4 / V100).

~~~bash
git clone git@github.com:res0nance1/clip-lora-reproduction.git ~/CLIP-LoRA
cd ~/CLIP-LoRA
bash setup/setup.sh                              # venv + requirements + all 9 datasets into ~/data
# or only the datasets you need:
DATASETS="eurosat dtd" bash setup/setup.sh
source ~/venvs/cliplora/bin/activate             # in every new terminal
~~~

Available datasets: `eurosat dtd oxford_flowers oxford_pets caltech101 fgvc food101 ucf101 stanford_cars` (+ optional `sun397`, ~37 GB).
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

| Dataset | Classes | Test images |
|---|---|---|
| EuroSAT | 10 | 8,100 |
| DTD | 47 | 1,692 |
| Flowers102 | 102 | 2,463 |
| OxfordPets | 37 | 3,669 |
| Caltech101 | 100 | 2,465 |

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

| Dataset | 1-shot (ours / paper) | 4-shot (ours / paper) | 16-shot (ours / paper) | Zero-shot (ours / paper) |
|---|---|---|---|---|
| EuroSAT | 72.47* / 72.3 | – / 84.9 | – / 92.1 | 42.22 / 47.5 |
| DTD | – / 54.3 | – / 63.8 | – / 72.0 | – / 43.6 |
| Flowers102 | – / 83.2 | – / 93.7 | – / 98.0 | – / 71.4 |
| OxfordPets | – / 92.3 | – / 91.0 | – / 92.4 | – / 89.1 |
| Caltech101 | – / 93.7 | – / 95.2 | – / 96.4 | – / 92.9 |

\* single seed so far.

### Extension

*In progress.*

## Repository structure

~~~
setup/      setup.sh (env + data), environment_freeze.txt
scripts/    run_repro.sh, parse_results.py
logs/       raw logs, one file per run: <dataset>_<shots>s_s<seed>.log
results/    repro_results.csv
clip/, datasets/, loralib/, main.py, lora.py, utils.py, run_utils.py   # original CLIP-LoRA code
~~~

## Contributions

- **MD Uthba Bin Anowar Binoy:** environment setup, data pipeline, repository.
- **Dmytro Panychuk:** reproduction runs.
- **Frederic Lechner:** extension experiments.
- All members: analysis of results and presentation.

## Acknowledgements

Code by Maxime Zanella and Ismail Ben Ayed ([CLIP-LoRA](https://github.com/MaxZanella/CLIP-LoRA)), built on [CoOp](https://github.com/KaiyangZhou/CoOp) and [Tip-Adapter](https://github.com/gaopengcuhk/Tip-Adapter).
