#!/bin/bash
cd /login2-data/leesangjun/SJ/actquant/rloop; source scripts/kit.sh; B=scouts/261215-1152-headroom-cyp8
cp $B/candidates.md $B/candidates_pre.md
python3 - <<'PY'
B='scouts/261215-1152-headroom-cyp8'; import os,re
out=['# Candidates (batch 261215-1152-headroom-cyp8; order random; source hidden; after the pre-gate attack and its repair)\n']
for k in ['K1','K2','K3']:
    body=open(f'{B}/prerepair_{k}.md').read().split('```repair')[0].rstrip()
    if not body.lstrip().startswith(f'## {k}'): body=f'## {k}\n'+body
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
