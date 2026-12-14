#!/bin/bash
# attack -> pre-gate repair -> both gates (PROCESS.md step 1); PI reads after
cd /login2-data/leesangjun/SJ/actquant/rloop; source scripts/kit.sh; B=scouts/261215-0400-motivation
cxmr "$PWD/$B/pk_codex" "$PWD/$B/attack_K1.md" "$PWD/$B/attack_K1.jsonl" "$PWD/$B/codex_1.jsonl" attack_K1.md &
clr "$PWD/$B/pk_claude" "$PWD/$B/attack_K2.md" "$PWD/$B/attack_K2.json" "$PWD/$B/claude_1.json" attack_K2.md
wait
python3 - <<'PY'
import re,os,shutil
B='scouts/261215-0400-motivation'
t=open(f'{B}/candidates.md').read()
secs=dict(re.findall(r'^## (K\d)\n(.*?)(?=^## K\d|\Z)', t, re.S|re.M))
for k,seat in {'K1':'claude','K2':'codex'}.items():
    d=f'{B}/pk_{seat}/prerepair_{k}'; os.makedirs(d,exist_ok=True)
    shutil.copy('prompts/scout_repair.md', f'{d}/PROMPT.md')
    open(f'{d}/candidate.md','w').write(f'## {k}\n'+secs[k])
    a=open(f'{B}/attack_{k}.md').read() if os.path.exists(f'{B}/attack_{k}.md') else '(attack missing)'
    open(f'{d}/objections.md','w').write(f'# Objections to {k}\n## Pre-gate attack (other scout seat; answer as a repair, not counted as the post-gate repair)\n{a}\n')
PY
clr "$PWD/$B/pk_claude" "$PWD/$B/prerepair_K1.md" "$PWD/$B/prerepair_K1.json" "$PWD/$B/claude_1.json" prerepair_K1/PROMPT.md &
cxmr "$PWD/$B/pk_codex" "$PWD/$B/prerepair_K2.md" "$PWD/$B/prerepair_K2.jsonl" "$PWD/$B/codex_1.jsonl" prerepair_K2/PROMPT.md
wait
cp $B/candidates.md $B/candidates_pre.md
python3 - <<'PY'
B='scouts/261215-0400-motivation'; import os
out=['# Candidates (batch 261215-0400-motivation; order random; source hidden; after the pre-gate attack and its repair)\n']
for k in ['K1','K2']:
    f=f'{B}/prerepair_{k}.md'
    if os.path.exists(f):
        body=open(f).read().split('```repair')[0].rstrip()
        if not body.lstrip().startswith(f'## {k}'): body=f'## {k}\n'+body
    else:
        import re; t=open(f'{B}/candidates_pre.md').read(); body='## '+k+'\n'+dict(re.findall(r'^## (K\d)\n(.*?)(?=^## K\d|\Z)', t, re.S|re.M))[k]
    out.append(body+'\n')
open(f'{B}/candidates.md','w').write('\n'.join(out))
PY
for g in gate_codex gate_claude; do
  python scripts/packet.py $B/$g CHARTER.md process/frontier.md HISTORY.md process/theses.md knowledge/claims_index.md experiments/index.md knowledge/graveyard.jsonl knowledge/outcomes.jsonl knowledge/literature >/dev/null
  cp $B/candidates.md $B/$g/candidates.md; cp prompts/value_gate.md $B/$g/PROMPT.md; python3 scripts/directives.py gate > $B/$g/directives.md
done
cx "$PWD/$B/gate_codex" "$PWD/$B/gate_codex.md" "$PWD/$B/gate_codex.jsonl" &
cl "$PWD/$B/gate_claude" "$PWD/$B/gate_claude.md" "$PWD/$B/gate_claude.json"
wait
touch $B/chain.done
