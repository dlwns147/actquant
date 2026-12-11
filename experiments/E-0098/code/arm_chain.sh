#!/bin/bash
# arm_chain.sh w4fp [smoke]: A0 anchor = W4 awqclipstd packed + bf16 KV (no quantization, no rotation) + fp32 state. full: E-0090's 200 items, then new200 (resume-safe by item id) -> /SSD/actquant_rloop/E-0098/raw/A0_w4fp_{e90,new200}.jsonl. smoke: 2 items, cap 256 -> /SSD/actquant_rloop/E-0098/smoke/.
if [ "$1" = smoke ]; then
  python -u $E98/code/run97m.py --arm w4fp --name A0_w4fp --out /SSD/actquant_rloop/E-0098/smoke --sel smoke --nitems 2 --cap 256 --B 2 || exit $?
  exit 0
fi
R=/SSD/actquant_rloop/E-0098/raw
python -u $E98/code/run97m.py --arm w4fp --name A0_w4fp --out $R --sel all --tag _e90 || exit $?
python -u $E98/code/run97m.py --arm w4fp --name A0_w4fp --out $R --sel all --items $E97/results/items/new200.json --tag _new200 || exit $?
