#!/bin/bash
cd /login2-data/leesangjun/SJ/actquant/rloop; source scripts/kit.sh
cxs $PWD/scouts/261214-0300-search/reader $PWD/scouts/261214-0300-search/reader/answer.md $PWD/scouts/261214-0300-search/reader/answer.jsonl
python3 scripts/literature.py add scouts/261214-0300-search/reader/answer.md --batch scouts/261214-0300-search --by codex
python3 scripts/literature.py slice --areas "allocation search; memory budget; kv cache; recurrent state; mixed precision" --out /dev/null
bash scripts/scout_batch.sh scouts/261214-0300-search "allocation search; memory budget; kv cache; recurrent state; mixed precision"
