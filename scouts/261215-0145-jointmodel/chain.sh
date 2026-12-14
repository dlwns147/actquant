#!/bin/bash
cd /login2-data/leesangjun/SJ/actquant/rloop; source scripts/kit.sh; B=scouts/261215-0145-jointmodel
cxs "$PWD/$B/lit" "$PWD/$B/lit.md" "$PWD/$B/lit.jsonl" && python3 scripts/literature.py add $B/lit.md --batch $B --by codex
bash scripts/scout_batch.sh $B "recurrent state; kv cache; quantization error model; error propagation; bit allocation"
touch $B/chain.done
