#!/bin/bash
# E-0128 p65 worker inside the Slurm container (cwd /SSD/actquant_rloop/E-0128). usage: p65w.sh <shard i | smoke>. Stride 16, D=128 (p61 teacher_D128 reused), W4 model, K3 KV, 128 windows.
# width 3 needs code52 first on PYTHONPATH. Skips if p65/done/<name> exists.
S=$1; M=/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16; export PYTHONPATH=/SSD/actquant_rloop/E-0128/code52:$PYTHONPATH
if [ "$S" = smoke ]; then TAGS="U_base U_st_0_0_2 U_st_0_0_3 U_st_0_0_8"; else TAGS=$(cat p65/shards/s$S.txt); fi
[ -e p65/done/$S ] && { echo already done; exit 0; }
CELLS=$(for t in $TAGS; do echo PLAN=p65/urun=$t:1000; done | paste -sd,)
python -u code52/strided128_p44.py --traces p61/traces_D128.json --items p61/items_D128.json --teacher-file p61/teacher_D128.pt --model $M --nwin 128 --strides 16 --out p65/cells_s16_$S --cells "$CELLS" && touch p65/done/$S
