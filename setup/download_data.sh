#!/bin/bash
set -e
DATA=~/data
mkdir -p $DATA && cd $DATA

echo "=== EuroSAT ==="
mkdir -p eurosat && cd eurosat
wget -c -T 30 -t 2 http://madm.dfki.de/files/sentinel/EuroSAT.zip || \
  wget -c -O EuroSAT.zip "https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip?download=1"
unzip -q -o EuroSAT.zip
[ -d EuroSAT_RGB ] && mv EuroSAT_RGB 2750
gdown 1Ip7yaCWFi0eaOFUGga0lUdVi_DDQth1o -O split_zhou_EuroSAT.json
cd $DATA

echo "=== DTD ==="
wget -c https://www.robots.ox.ac.uk/~vgg/data/dtd/download/dtd-r1.0.1.tar.gz
tar xzf dtd-r1.0.1.tar.gz
gdown 1u3_QfB467jqHgNXC00UIzbLZRQCg2S7x -O dtd/split_zhou_DescribableTextures.json

echo "=== Flowers102 ==="
mkdir -p oxford_flowers && cd oxford_flowers
wget -c https://www.robots.ox.ac.uk/~vgg/data/flowers/102/102flowers.tgz
wget -c https://www.robots.ox.ac.uk/~vgg/data/flowers/102/imagelabels.mat
tar xzf 102flowers.tgz
gdown 1AkcxCXeK_RCGCEC_GvmWxjcjaNhu-at0 -O cat_to_name.json
gdown 1Pp0sRXzZFZq15zVOzKjKBu4A9i01nozT -O split_zhou_OxfordFlowers.json
cd $DATA

echo "=== OxfordPets ==="
mkdir -p oxford_pets && cd oxford_pets
wget -c https://www.robots.ox.ac.uk/~vgg/data/pets/data/images.tar.gz
wget -c https://www.robots.ox.ac.uk/~vgg/data/pets/data/annotations.tar.gz
tar xzf images.tar.gz && tar xzf annotations.tar.gz
gdown 1501r8Ber4nNKvmlFVQZ8SeUHTcdTTEqs -O split_zhou_OxfordPets.json
cd $DATA

echo "=== Caltech101 ==="
mkdir -p caltech-101 && cd caltech-101
wget -c -O caltech-101.zip "https://data.caltech.edu/records/mzrjq-6wc02/files/caltech-101.zip?download=1"
unzip -q -o caltech-101.zip
tar xzf caltech-101/101_ObjectCategories.tar.gz
gdown 1hyarUivQE36mY6jSomru6Fjd-JzwcCzN -O split_zhou_Caltech101.json
cd $DATA

echo "DONE"

# code expects different folder names than DATASETS.md
cd ~/data
ln -sfn dtd DTD
ln -sfn oxford_flowers Flower102
ln -sfn oxford_pets OxfordPets
ln -sfn caltech-101 Caltech101
rm -rf caltech-101/__MACOSX caltech-101/caltech-101
