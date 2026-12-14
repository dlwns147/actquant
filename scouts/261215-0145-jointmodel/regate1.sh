#!/bin/bash
cd /login2-data/leesangjun/SJ/actquant/rloop; source scripts/kit.sh; B=scouts/261215-0145-jointmodel
cxr "$PWD/$B/gate_codex" "$PWD/$B/regate_1_codex.md" "$PWD/$B/regate_1_codex.jsonl" "$PWD/$B/gate_codex.jsonl" revise_1/PROMPT.md &
clr "$PWD/$B/gate_claude" "$PWD/$B/regate_1_claude.md" "$PWD/$B/regate_1_claude.json" "$PWD/$B/gate_claude.json" revise_1/PROMPT.md
wait
touch $B/regate1.done
