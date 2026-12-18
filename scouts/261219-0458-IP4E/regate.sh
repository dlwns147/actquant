cd /login2-data/leesangjun/SJ/actquant/rloop; source scripts/kit.sh
case $1 in
codex) cxr /login2-data/leesangjun/SJ/actquant/rloop/scouts/261219-0458-IP4E/gate_codex /login2-data/leesangjun/SJ/actquant/rloop/scouts/261219-0458-IP4E/regate_K4_codex.md /login2-data/leesangjun/SJ/actquant/rloop/scouts/261219-0458-IP4E/regate_K4_codex.jsonl /login2-data/leesangjun/SJ/actquant/rloop/scouts/261219-0458-IP4E/gate_codex.jsonl revise_1/PROMPT.md;;
claude) clr /login2-data/leesangjun/SJ/actquant/rloop/scouts/261219-0458-IP4E/gate_claude /login2-data/leesangjun/SJ/actquant/rloop/scouts/261219-0458-IP4E/regate_K4_claude.md /login2-data/leesangjun/SJ/actquant/rloop/scouts/261219-0458-IP4E/regate_K4_claude.json /login2-data/leesangjun/SJ/actquant/rloop/scouts/261219-0458-IP4E/gate_claude.json revise_1/PROMPT.md;;
esac
