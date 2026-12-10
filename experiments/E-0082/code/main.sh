#!/bin/bash
# the whole chain: item 2 (all layers, both splits) -> item 3 (CPU) -> item 4 -> finalize
set -e
python -u code/run82.py --mode item2 --out results/raw/item2
python -u code/realloc.py
python -u code/run82.py --mode item4 --out results/raw/item4
bash code/finalize.sh
