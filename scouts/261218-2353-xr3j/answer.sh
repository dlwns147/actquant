cd /login2-data/leesangjun/SJ/actquant/rloop; source scripts/kit.sh
case $1 in
codex) cxmr /login2-data/leesangjun/SJ/actquant/rloop/scouts/261218-2353-xr3j/pk_codex /login2-data/leesangjun/SJ/actquant/rloop/scouts/261218-2353-xr3j/answer_codex.md /login2-data/leesangjun/SJ/actquant/rloop/scouts/261218-2353-xr3j/answer_codex.jsonl /login2-data/leesangjun/SJ/actquant/rloop/scouts/261218-2353-xr3j/attack_by_codex.jsonl answer/PROMPT.md;;
claude) clsr /login2-data/leesangjun/SJ/actquant/rloop/scouts/261218-2353-xr3j/pk_claude /login2-data/leesangjun/SJ/actquant/rloop/scouts/261218-2353-xr3j/answer_claude.md /login2-data/leesangjun/SJ/actquant/rloop/scouts/261218-2353-xr3j/answer_claude.json /login2-data/leesangjun/SJ/actquant/rloop/scouts/261218-2353-xr3j/attack_by_claude.json answer/PROMPT.md;;
esac
