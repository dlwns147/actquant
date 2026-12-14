#!/bin/bash
cd /login2-data/leesangjun/SJ/actquant/rloop; source scripts/kit.sh; B=scouts/261214-1800-method
CODEX_ONLY=1 bash scripts/scout_batch.sh $B "recurrent state; mixed precision; kv cache; memory budget; allocation search"
python3 scripts/candidates.py $B --add $B/pi.md || exit 1
python scripts/packet.py $B/gate_codex CHARTER.md process/frontier.md HISTORY.md process/theses.md knowledge/claims_index.md experiments/index.md knowledge/graveyard.jsonl knowledge/outcomes.jsonl knowledge/literature >/dev/null
cp $B/candidates.md $B/gate_codex/; cp prompts/value_gate.md $B/gate_codex/PROMPT.md; python3 scripts/directives.py gate > $B/gate_codex/directives.md
cx "$PWD/$B/gate_codex" "$PWD/$B/gate_codex.md" "$PWD/$B/gate_codex.jsonl"
python3 scripts/candidates.py $B --claude > $B/claude_ids.txt 2>&1
if [ -s $B/candidates_claude.md ]; then
  python scripts/packet.py $B/gate_claude CHARTER.md process/frontier.md HISTORY.md process/theses.md knowledge/claims_index.md experiments/index.md knowledge/graveyard.jsonl knowledge/outcomes.jsonl knowledge/literature >/dev/null
  cp $B/candidates_claude.md $B/gate_claude/candidates.md; cp prompts/value_gate.md $B/gate_claude/PROMPT.md; python3 scripts/directives.py gate > $B/gate_claude/directives.md
  cl "$PWD/$B/gate_claude" "$PWD/$B/gate_claude.md" "$PWD/$B/gate_claude.json"
fi
touch $B/chain.done
