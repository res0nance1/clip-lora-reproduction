#!/bin/bash
# One-command setup: Python env + requirements + datasets.
# Usage:
#   bash setup/setup.sh                                  # all 8 datasets
#   DATASETS="eurosat dtd" bash setup/setup.sh           # only some
#   DATASETS="sun397" bash setup/setup.sh                # optional, ~37 GB
# Already downloaded datasets are skipped, so the script can be re-run safely.
set -e
REPO=$(cd "$(dirname "$0")/.." && pwd)
DATA=${DATA:-$HOME/data}
VENV=${VENV:-$HOME/venvs/cliplora}
DATASETS=${DATASETS:-"eurosat dtd oxford_flowers oxford_pets caltech101 fgvc food101 ucf101 stanford_cars"}

# ---------- 1. Python environment ----------
[ -d "$VENV" ] || python -m venv "$VENV" --system-site-packages   # reuses preinstalled PyTorch
source "$VENV/bin/activate"
pip install -q -r "$REPO/requirements.txt"
python -c "import torch; print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available())"

# ---------- 2. Datasets ----------
mkdir -p "$DATA" && cd "$DATA"

get_eurosat() {
  if [ -f eurosat/split_zhou_EuroSAT.json ]; then echo "skip"; return; fi
  mkdir -p eurosat && cd eurosat
  wget -c -T 30 -t 2 http://madm.dfki.de/files/sentinel/EuroSAT.zip || \
    wget -c -O EuroSAT.zip "https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip?download=1"
  unzip -q -o EuroSAT.zip && rm EuroSAT.zip
  if [ -d EuroSAT_RGB ]; then mv EuroSAT_RGB 2750; fi
  gdown 1Ip7yaCWFi0eaOFUGga0lUdVi_DDQth1o -O split_zhou_EuroSAT.json
  cd "$DATA"
}

get_dtd() {
  if [ -f dtd/split_zhou_DescribableTextures.json ]; then echo "skip"; return; fi
  wget -c https://www.robots.ox.ac.uk/~vgg/data/dtd/download/dtd-r1.0.1.tar.gz
  tar xzf dtd-r1.0.1.tar.gz && rm dtd-r1.0.1.tar.gz
  gdown 1u3_QfB467jqHgNXC00UIzbLZRQCg2S7x -O dtd/split_zhou_DescribableTextures.json
}

get_oxford_flowers() {
  if [ -f oxford_flowers/split_zhou_OxfordFlowers.json ]; then echo "skip"; return; fi
  mkdir -p oxford_flowers && cd oxford_flowers
  wget -c https://www.robots.ox.ac.uk/~vgg/data/flowers/102/102flowers.tgz
  wget -c https://www.robots.ox.ac.uk/~vgg/data/flowers/102/imagelabels.mat
  tar xzf 102flowers.tgz && rm 102flowers.tgz
  gdown 1AkcxCXeK_RCGCEC_GvmWxjcjaNhu-at0 -O cat_to_name.json
  gdown 1Pp0sRXzZFZq15zVOzKjKBu4A9i01nozT -O split_zhou_OxfordFlowers.json
  cd "$DATA"
}

get_oxford_pets() {
  if [ -f oxford_pets/split_zhou_OxfordPets.json ]; then echo "skip"; return; fi
  mkdir -p oxford_pets && cd oxford_pets
  wget -c https://www.robots.ox.ac.uk/~vgg/data/pets/data/images.tar.gz
  wget -c https://www.robots.ox.ac.uk/~vgg/data/pets/data/annotations.tar.gz
  tar xzf images.tar.gz && tar xzf annotations.tar.gz && rm *.tar.gz
  gdown 1501r8Ber4nNKvmlFVQZ8SeUHTcdTTEqs -O split_zhou_OxfordPets.json
  cd "$DATA"
}

get_caltech101() {
  if [ -f caltech-101/split_zhou_Caltech101.json ]; then echo "skip"; return; fi
  mkdir -p caltech-101 && cd caltech-101
  # original vision.caltech.edu URL is dead -> CaltechDATA
  wget -c -O caltech-101.zip "https://data.caltech.edu/records/mzrjq-6wc02/files/caltech-101.zip?download=1"
  unzip -q -o caltech-101.zip
  tar xzf caltech-101/101_ObjectCategories.tar.gz
  rm -rf caltech-101.zip caltech-101 __MACOSX
  gdown 1hyarUivQE36mY6jSomru6Fjd-JzwcCzN -O split_zhou_Caltech101.json
  cd "$DATA"
}

get_fgvc() {
  if [ -f fgvc_aircraft/images_variant_test.txt ]; then echo "skip"; return; fi
  wget -c https://www.robots.ox.ac.uk/~vgg/data/fgvc-aircraft/archives/fgvc-aircraft-2013b.tar.gz
  tar xzf fgvc-aircraft-2013b.tar.gz
  rm -rf fgvc_aircraft && mv fgvc-aircraft-2013b/data fgvc_aircraft
  rm -rf fgvc-aircraft-2013b fgvc-aircraft-2013b.tar.gz
}

get_food101() {
  if [ -f food-101/split_zhou_Food101.json ]; then echo "skip"; return; fi
  wget -c https://data.vision.ee.ethz.ch/cvl/food-101.tar.gz
  tar xzf food-101.tar.gz && rm food-101.tar.gz
  gdown 1QK0tGi096I0Ba6kggatX1ee6dJFIcEJl -O food-101/split_zhou_Food101.json
}

get_ucf101() {
  if [ -f ucf101/split_zhou_UCF101.json ]; then echo "skip"; return; fi
  mkdir -p ucf101 && cd ucf101
  gdown 10Jqome3vtUA2keJkNanAiFpgbyC9Hc2O -O UCF-101-midframes.zip
  unzip -q -o UCF-101-midframes.zip && rm -rf UCF-101-midframes.zip __MACOSX
  gdown 1I0S0q91hJfsV9Gf4xDIjgDq4AqBNJb1y -O split_zhou_UCF101.json
  cd "$DATA"
}

get_stanford_cars() {
  # official Stanford URLs are dead -> unofficial CoOp-format mirror on Hugging Face
  if [ -f stanford_cars/split_zhou_StanfordCars.json ]; then echo "skip"; return; fi
  wget -c -O stanford_cars.zip "https://huggingface.co/zhengli97/prompt_learning_dataset/resolve/main/stanford_cars.zip"
  unzip -q stanford_cars.zip && rm stanford_cars.zip
}

get_sun397() {
  # Princeton URL is dead (404) -> unofficial CoOp-format mirror on Hugging Face (~39 GB, ~80 GB peak while unzipping)
  if [ -f sun397/split_zhou_SUN397.json ]; then echo "skip"; return; fi
  wget -c -O sun397.zip "https://huggingface.co/zhengli97/prompt_learning_dataset/resolve/main/sun397.zip"
  unzip -q sun397.zip && rm sun397.zip
}

for d in $DATASETS; do
  echo "=== $d ==="
  "get_$d"
done

# ---------- 3. Folder names expected by the code (differ from DATASETS.md) ----------
[ -d dtd ]            && ln -sfn dtd DTD
[ -d oxford_flowers ] && ln -sfn oxford_flowers Flower102
[ -d oxford_pets ]    && ln -sfn oxford_pets OxfordPets
[ -d caltech-101 ]    && ln -sfn caltech-101 Caltech101
[ -d food-101 ]       && ln -sfn food-101 Food101
[ -d ucf101 ]         && ln -sfn ucf101 UCF101
[ -d stanford_cars ]  && ln -sfn stanford_cars StanfordCars
[ -d sun397 ]         && ln -sfn sun397 SUN397

echo "DONE. Data in $DATA:"
ls "$DATA"
