cd /login2-data/leesangjun/SJ/actquant/rloop; source scripts/kit.sh; I=1219-1822-G_80-S1; D=process/ideas/$I
while kill -0 $1 2>/dev/null; do sleep 3; done
python3 scripts/idea.py valid $I || { echo "form still refused"; exit 1; }
idea_appeal $I $D/appeal_facts.md
