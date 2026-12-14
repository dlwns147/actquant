#!/bin/bash
cd /login2-data/leesangjun/SJ/actquant/rloop; source scripts/kit.sh; B=scouts/261215-0145-jointmodel
for g in gate_codex gate_claude; do
  python scripts/packet.py $B/$g CHARTER.md process/frontier.md HISTORY.md process/theses.md knowledge/claims_index.md experiments/index.md knowledge/graveyard.jsonl knowledge/outcomes.jsonl knowledge/literature >/dev/null
  cp $B/candidates.md $B/$g/candidates.md; cp prompts/value_gate.md $B/$g/PROMPT.md; python3 scripts/directives.py gate > $B/$g/directives.md
done
cx "$PWD/$B/gate_codex" "$PWD/$B/gate_codex.md" "$PWD/$B/gate_codex.jsonl" &
cl "$PWD/$B/gate_claude" "$PWD/$B/gate_claude.md" "$PWD/$B/gate_claude.json"
wait
touch $B/gate.done
