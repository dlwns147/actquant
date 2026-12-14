#!/bin/bash
cd /login2-data/leesangjun/SJ/actquant/rloop; source scripts/kit.sh; B=scouts/261215-0145-jointmodel
cxmr "$PWD/$B/pk_codex" "$PWD/$B/prerepair_K2.md" "$PWD/$B/prerepair_K2.jsonl" "$PWD/$B/codex_1.jsonl" prerepair_K2/PROMPT.md &
clr "$PWD/$B/pk_claude" "$PWD/$B/prerepair_K1.md" "$PWD/$B/prerepair_K1.json" "$PWD/$B/claude_1.json" prerepair_K1/PROMPT.md
clr "$PWD/$B/pk_claude" "$PWD/$B/prerepair_K3.md" "$PWD/$B/prerepair_K3.json" "$PWD/$B/claude_1.json" prerepair_K3/PROMPT.md
wait
touch $B/prerepair.done
