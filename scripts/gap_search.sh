#!/bin/bash
# gap_search.sh <scouts/dir>: the calls of one gap search (PROCESS.md "Step 1: Gap search"), from the map of the best methods to result.md. No decisions.
# kit.sh `gap` starts it in the background; after a failure `gap_go <dir>` goes on: a step whose answer exists is kept.
set -u
B=${1:?scouts/dir}
cd "$(dirname "$0")/.." && [ -f CHARTER.md ] || { echo "run from a project" >&2; exit 2; }
[ -s "$B/topic.txt" ] || { echo "$B is not a gap search (no topic.txt)" >&2; exit 2; }
source scripts/kit.sh
A=$PWD/$B; T=$(head -1 "$B/topic.txt")
py() { python3 scripts/gap.py "$@"; }
stop() { echo "STOPPED at $1: read $B/*.err and the call records; go on: gap_go $B" | tee "$B/gap.done"; exit 1; }
rm -f "${B:?}/gap.done"
if [ ! -s "$B/frontier.md" ]; then                     # 1. what works best now on this topic, by two blind readers
  py readers "$B" || stop "the readers' packets"
  { [ -s "$B/reader_codex.md" ] || cxs "$A/reader_codex" "$A/reader_codex.md" "$A/reader_codex.jsonl"; } & P1=$!
  { [ -s "$B/reader_claude.md" ] || cls "$A/reader_claude" "$A/reader_claude.md" "$A/reader_claude.json"; } & P2=$!
  wait $P1; wait $P2
  for m in codex claude; do [ -s "$B/reader_$m.md" ] && python3 scripts/literature.py add "$B/reader_$m.md" --batch "$B" --by "$m"; done
  py frontier "$B" || stop "the map of the best methods"
fi
if ! grep -q '^ended' "$B/batch.done" 2>/dev/null; then # 2. the scouts, two stages, the kit's prompts; their slice: the topic and this search's papers
  GAP_SEARCH=1 bash scripts/scout_batch.sh "$B" "$T; $B" || stop "the scouts ($(tail -1 "$B/batch.done" 2>/dev/null))"
fi
if [ -e "$B/codex.FAILED" ] && [ -e "$B/claude.FAILED" ]; then
  rm -f "${B:?}/batch.done" "${B:?}/codex.FAILED" "${B:?}/claude.FAILED"; stop "the scouts (both failed)"; fi
[ -s "$B/candidates.md" ] || python3 scripts/candidates.py "$B" || stop "the candidates"
if grep -q '^## K' "$B/candidates.md"; then            # 3. both gates on every candidate, one repair by its author, both gates again
  [ -s "$B/gate_codex/PROMPT.md" ] && [ -s "$B/gate_claude/PROMPT.md" ] || py gates "$B" || stop "the gates' packets"
  { [ -s "$B/gate_codex.md" ] || cx "$A/gate_codex" "$A/gate_codex.md" "$A/gate_codex.jsonl"; } & P1=$!
  { [ -s "$B/gate_claude.md" ] || cl "$A/gate_claude" "$A/gate_claude.md" "$A/gate_claude.json"; } & P2=$!
  wait $P1; r1=$?; wait $P2; r2=$?; [ $r1 = 0 ] && [ $r2 = 0 ] || stop "the gates (codex $r1, claude $r2)"
  R=$(py apply "$B") || stop "a gate's answer (gap.err; move that answer away to ask again)"
  PS=
  while read -r k m; do [ -n "$k" ] && [ ! -s "$B/repair_$k.md" ] || continue
    if [ "$m" = codex ]; then cxm "$A/repair_$k" "$A/repair_$k.md" "$A/repair_$k.jsonl" & else cls "$A/repair_$k" "$A/repair_$k.md" "$A/repair_$k.json" & fi
    PS="$PS $!"; done <<< "$R"
  for p in $PS; do wait "$p" || stop "a repair"; done
  n=$(py regate "$B") || stop "the second round's packets"
  if [ "$n" != none ]; then
    { [ -s "$B/regate_codex.md" ] || cxr "$A/gate_codex" "$A/regate_codex.md" "$A/regate_codex.jsonl" "$A/gate_codex.jsonl" revise_1/PROMPT.md; } & P1=$!
    { [ -s "$B/regate_claude.md" ] || clr "$A/gate_claude" "$A/regate_claude.md" "$A/regate_claude.json" "$A/gate_claude.json" revise_1/PROMPT.md; } & P2=$!
    wait $P1; r1=$?; wait $P2; r2=$?; [ $r1 = 0 ] && [ $r2 = 0 ] || stop "the second round (codex $r1, claude $r2)"
  fi
  for m in gate_codex gate_claude regate_codex regate_claude; do
    [ -s "$B/$m.md" ] && python3 scripts/literature.py add "$B/$m.md" --batch "$B" --by "${m#*gate_}" >/dev/null 2>&1; done
fi
py result "$B" || stop "the result table"
echo "ended: $B/result.md" | tee "$B/gap.done"
