#!/bin/bash
cd /login2-data/leesangjun/SJ/actquant/rloop; source scripts/kit.sh; B=scouts/261214-1800-method
cxmr "$PWD/$B/pk_codex" "$PWD/$B/repair_1_codex.md" "$PWD/$B/repair_1_codex.jsonl" "$PWD/$B/codex_1.jsonl" repair_1/PROMPT.md &
cls "$PWD/$B/pk_pi" "$PWD/$B/repair_1_pi.md" "$PWD/$B/repair_1_pi.json" &
wait
mkdir -p $B/gate_codex/revise_1
{ echo "# Re-gate after repair 1 (last repair) — batch 261214-1800-method"
  echo; echo "Old ids: K1 (PI candidate) and K2. Each author's repaired section follows verbatim; the author lists what changed and which gate reason each change answers. A section that says 'dropped:' is withdrawn."
  for k in K1:repair_1_pi.md K2:repair_1_codex.md; do echo; echo "# Revised ${k%%:*} (author's repair 1)"; echo; cat $B/${k#*:}; done; } > $B/gate_codex/revise_1/candidate.md
cat $B/pk_pi/repair_1/objections.md $B/pk_codex/repair_1/objections.md > $B/gate_codex/revise_1/objections.md
cp prompts/value_gate_revise.md $B/gate_codex/revise_1/PROMPT.md
cxr "$PWD/$B/gate_codex" "$PWD/$B/regate_1.md" "$PWD/$B/regate_1.jsonl" "$PWD/$B/gate_codex.jsonl" revise_1/PROMPT.md
touch $B/chain2.done
