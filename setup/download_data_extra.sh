#!/bin/bash
# Extra datasets: FGVC Aircraft, Food101, UCF101 (+ SUN397 if WITH_SUN=1)
set -e
source ~/venvs/cliplora/bin/activate
DATA=~/data
mkdir -p $DATA && cd $DATA

echo "=== FGVC Aircraft ==="
wget -c https://www.robots.ox.ac.uk/~vgg/data/fgvc-aircraft/archives/fgvc-aircraft-2013b.tar.gz
tar xzf fgvc-aircraft-2013b.tar.gz
rm -rf fgvc_aircraft && mv fgvc-aircraft-2013b/data fgvc_aircraft
rm -rf fgvc-aircraft-2013b fgvc-aircraft-2013b.tar.gz

echo "=== Food101 ==="
wget -c https://data.vision.ee.ethz.ch/cvl/food-101.tar.gz
tar xzf food-101.tar.gz && rm food-101.tar.gz
gdown 1QK0tGi096I0Ba6kggatX1ee6dJFIcEJl -O food-101/split_zhou_Food101.json

echo "=== UCF101 ==="
mkdir -p ucf101 && cd ucf101
gdown 10Jqome3vtUA2keJkNanAiFpgbyC9Hc2O -O UCF-101-midframes.zip
unzip -q -o UCF-101-midframes.zip && rm UCF-101-midframes.zip
rm -rf __MACOSX
gdown 1I0S0q91hJfsV9Gf4xDIjgDq4AqBNJb1y -O split_zhou_UCF101.json
cd $DATA

if [ "$WITH_SUN" = "1" ]; then
  echo "=== SUN397 (~37 GB) ==="
  mkdir -p sun397 && cd sun397
  wget -c http://vision.princeton.edu/projects/2010/SUN/SUN397.tar.gz
  tar xzf SUN397.tar.gz && rm SUN397.tar.gz
  gdown 1y2RD81BYuiyvebdN-JymPfyWYcd8_MUq -O split_zhou_SUN397.json
  cd $DATA
fi

# code expects different folder names than DATASETS.md
ln -sfn food-101 Food101
ln -sfn ucf101 UCF101
[ -d sun397 ] && ln -sfn sun397 SUN397
echo "DONE"
