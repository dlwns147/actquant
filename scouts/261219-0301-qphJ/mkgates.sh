set -e
cd /login2-data/leesangjun/SJ/actquant/rloop; R=$PWD; B=scouts/261219-0301-qphJ; source scripts/kit.sh
cp -n $B/candidates.md $B/candidates_pre_attack.md
python3 - $B <<'P'
import re,sys
B=sys.argv[1]; s=open(B+'/candidates_pre_attack.md').read(); head=re.split(r'(?m)^(?=## K\d+)',s)[0]; out=[head]
for k,f in (('K1','claude'),('K2','codex')):
    t=open(f'{B}/answer_{f}.md').read(); i=t.index(f'## {k}'); t=t[i:]
    t=re.split(r'(?m)^(?:\*\*Not verified|```searches|```repair)',t)[0]
    out.append(t.rstrip()+'\n\n')
open(B+'/candidates.md','w').write(''.join(out))
P
cp $B/candidates.md $B/candidates_claude.md
touch knowledge/graveyard.jsonl knowledge/outcomes.jsonl
for g in codex claude; do
python3 scripts/packet.py $B/gate_$g CHARTER.md process/frontier.md HISTORY.md process/theses.md knowledge/claims_index.md experiments/index.md knowledge/graveyard.jsonl knowledge/outcomes.jsonl knowledge/literature > /dev/null
{ cat prompts/value_gate.md; printf '\nAlso read pi_facts.md (facts looked up after the authors'"'"' answers).\n'; } > $B/gate_$g/PROMPT.md
python3 scripts/directives.py gate > $B/gate_$g/directives.md; cp $B/pi_facts.md $B/gate_$g/; cp $B/candidates.md $B/gate_$g/candidates.md
p=$(spawn $B/g_$g.log $B/g_$g.log bash $B/gate.sh $g); track $B/gate_$g $R/$B/gate_$g.md $p
done
grep -n "^## K" $B/gate_*/candidates.md
