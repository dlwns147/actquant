cd /login2-data/leesangjun/SJ/actquant/rloop; source scripts/kit.sh
case $1 in
codex) cxmr /login2-data/leesangjun/SJ/actquant/rloop/scouts/261219-0458-IP4E/pk_codex /login2-data/leesangjun/SJ/actquant/rloop/scouts/261219-0458-IP4E/attack_by_codex.md /login2-data/leesangjun/SJ/actquant/rloop/scouts/261219-0458-IP4E/attack_by_codex.jsonl /login2-data/leesangjun/SJ/actquant/rloop/scouts/261219-0458-IP4E/codex.jsonl attack/PROMPT.md;;
claude) clr /login2-data/leesangjun/SJ/actquant/rloop/scouts/261219-0458-IP4E/pk_claude /login2-data/leesangjun/SJ/actquant/rloop/scouts/261219-0458-IP4E/attack_by_claude.md /login2-data/leesangjun/SJ/actquant/rloop/scouts/261219-0458-IP4E/attack_by_claude.json /login2-data/leesangjun/SJ/actquant/rloop/scouts/261219-0458-IP4E/claude.json attack/PROMPT.md;;
pi) cls /login2-data/leesangjun/SJ/actquant/rloop/scouts/261219-0458-IP4E/pk_pi /login2-data/leesangjun/SJ/actquant/rloop/scouts/261219-0458-IP4E/attack_on_pi.md /login2-data/leesangjun/SJ/actquant/rloop/scouts/261219-0458-IP4E/attack_on_pi.json;;
esac
