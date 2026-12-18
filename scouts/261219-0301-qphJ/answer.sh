cd /login2-data/leesangjun/SJ/actquant/rloop; source scripts/kit.sh
case $1 in
codex) cxmr /login2-data/leesangjun/SJ/actquant/rloop/scouts/261219-0301-qphJ/pk_codex /login2-data/leesangjun/SJ/actquant/rloop/scouts/261219-0301-qphJ/answer_codex.md /login2-data/leesangjun/SJ/actquant/rloop/scouts/261219-0301-qphJ/answer_codex.jsonl /login2-data/leesangjun/SJ/actquant/rloop/scouts/261219-0301-qphJ/attack_by_codex.jsonl answer/PROMPT.md;;
claude) clr /login2-data/leesangjun/SJ/actquant/rloop/scouts/261219-0301-qphJ/pk_claude /login2-data/leesangjun/SJ/actquant/rloop/scouts/261219-0301-qphJ/answer_claude.md /login2-data/leesangjun/SJ/actquant/rloop/scouts/261219-0301-qphJ/answer_claude.json /login2-data/leesangjun/SJ/actquant/rloop/scouts/261219-0301-qphJ/attack_by_claude.json answer/PROMPT.md;;
esac
