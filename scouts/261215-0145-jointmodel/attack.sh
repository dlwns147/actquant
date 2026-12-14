#!/bin/bash
cd /login2-data/leesangjun/SJ/actquant/rloop; source scripts/kit.sh; B=scouts/261215-0145-jointmodel
cxmr "$PWD/$B/pk_codex" "$PWD/$B/attack_K1.md" "$PWD/$B/attack_K1.jsonl" "$PWD/$B/codex_1.jsonl" attack_K1.md &
cxmr_wait=$!
clr "$PWD/$B/pk_claude" "$PWD/$B/attack_K2.md" "$PWD/$B/attack_K2.json" "$PWD/$B/claude_1.json" attack_K2.md &
wait $cxmr_wait
cxmr "$PWD/$B/pk_codex" "$PWD/$B/attack_K3.md" "$PWD/$B/attack_K3.jsonl" "$PWD/$B/codex_1.jsonl" attack_K3.md
wait
touch $B/attack.done
