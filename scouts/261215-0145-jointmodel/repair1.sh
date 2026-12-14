#!/bin/bash
cd /login2-data/leesangjun/SJ/actquant/rloop; source scripts/kit.sh; B=scouts/261215-0145-jointmodel
cxmr "$PWD/$B/pk_codex" "$PWD/$B/repair_1_K2.md" "$PWD/$B/repair_1_K2.jsonl" "$PWD/$B/prerepair_K2.jsonl" repair_1_K2/PROMPT.md &
clsr "$PWD/$B/pk_claude" "$PWD/$B/repair_1_K1.md" "$PWD/$B/repair_1_K1.json" "$PWD/$B/prerepair_K1.json" repair_1_K1/PROMPT.md &
clsr "$PWD/$B/pk_claude" "$PWD/$B/repair_1_K3.md" "$PWD/$B/repair_1_K3.json" "$PWD/$B/prerepair_K3.json" repair_1_K3/PROMPT.md
wait
touch $B/repair1.done
