cd /login2-data/leesangjun/SJ/actquant/rloop; source scripts/kit.sh
case $1 in
claude) clr /login2-data/leesangjun/SJ/actquant/rloop/scouts/261219-0458-IP4E/pk_claude /login2-data/leesangjun/SJ/actquant/rloop/scouts/261219-0458-IP4E/answer_claude.md /login2-data/leesangjun/SJ/actquant/rloop/scouts/261219-0458-IP4E/answer_claude.json /login2-data/leesangjun/SJ/actquant/rloop/scouts/261219-0458-IP4E/attack_by_claude.json answer/PROMPT.md;;
k3) cxm /login2-data/leesangjun/SJ/actquant/rloop/scouts/261219-0458-IP4E/pk_codexK3 /login2-data/leesangjun/SJ/actquant/rloop/scouts/261219-0458-IP4E/answer_K3.md /login2-data/leesangjun/SJ/actquant/rloop/scouts/261219-0458-IP4E/answer_K3.jsonl;;
k4) cxm /login2-data/leesangjun/SJ/actquant/rloop/scouts/261219-0458-IP4E/pk_codexK4 /login2-data/leesangjun/SJ/actquant/rloop/scouts/261219-0458-IP4E/answer_K4.md /login2-data/leesangjun/SJ/actquant/rloop/scouts/261219-0458-IP4E/answer_K4.jsonl;;
esac
