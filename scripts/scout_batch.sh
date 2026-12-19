#!/bin/bash
# scout_batch.sh <batch dir> "<areas>": the PROCESS.md step-1 scout batch as one background job (no decisions).
# Start it from the project root with
#   source scripts/kit.sh; spawn $B/batch.out $B/batch.err bash scripts/scout_batch.sh $B "$A"
# It registers itself in process/calls_running.txt (watch.py wakes when it ends) and writes $B/batch.done at the end.
# The PI decides before it: the batch dir, the areas (rotated; read with the scope), and $B/observations.md
# (process/observations.md reordered as PROCESS.md says; without it the file is copied as it is and the batch says so).
# It stops (exit 4, nothing spent) when process/frontier.md is missing, unfilled or older than 14 days
# (scripts/frontier_check.py): refresh the frontier first. It stops (exit 3) when the literature slice of the areas has no paper: refresh the area with a
# literature reader first (PROCESS.md "Inputs"), or name other areas.
# What it does: rotates the seats from the last roles.txt (literature / observations), writes the literature slice
# (warns under 10 papers), builds both packets (the PI's leads.md in stage 2 only), runs both scouts in two stages,
# files every searches block with literature.py add (searches / refs / map.jsonl), marks a failed seat <seat>.FAILED
# and a seat with no gap <seat>.EMPTY. It stops (exit 5) when the last two batches on the same areas adopted nothing and
# $B/areas.md has no `- New fact:` line; the dispositions of the last two go to stage 2 (scripts/candidates.py --prior).
# It stops (exit 6) when $B/areas.md names no `- Plan step: <plan id> S<k>` of an agreed plan, or the plan's scout cap is
# spent (scripts/plan.py check; not for CODEX_ONLY).
# It stops (exit 7, not for CODEX_ONLY) when the last batch has candidates but no dispositions.md (apply it first), or
# ended under 3 h ago and $B/areas.md has no `- Why now:` line (12-18: eight small batches in one day, ~1 adoption each).
# GAP_SEARCH=1 (scripts/gap_search.sh): the search's own $B/frontier.md is the one checked, and the request replaces the pacing.
set -u
B=${1:?batch dir}; A=${2:?areas}
cd "$(dirname "$0")/.." 2>/dev/null && [ -f scripts/kit.sh ] || { echo "run from a project with scripts/kit.sh" >&2; exit 2; }
source scripts/kit.sh
mkdir -p "$B"
[ -n "${GAP_SEARCH:-}" ] || track "batch/$(basename "$B")" "$B/batch.done" $$     # inside gap_search.sh: one wake, at its end
f=$(python3 scripts/frontier_check.py ${GAP_SEARCH:+--file "$B/frontier.md"} 2>&1) || { echo "STOP (frontier first): $f" | tee "$B/batch.done"; exit 4; }
if [ -z "${CODEX_ONLY:-}${GAP_SEARCH:-}" ]; then   # pacing: one larger batch, not many small ones (PROCESS "When to run")
  prev=$(ls -dt scouts/*/batch.done 2>/dev/null | grep -v "^$B/" | head -1); pb=${prev%/batch.done}
  if [ -n "$prev" ] && [ -s "$pb/candidates.md" ] && [ ! -s "$pb/dispositions.md" ]; then
    echo "STOP (pacing): $pb has candidates and no dispositions.md: apply its gates first" | tee "$B/batch.done"; exit 7; fi
  if [ -n "$prev" ] && [ $(( $(date +%s) - $(stat -c %Y "$prev") )) -lt 10800 ] && ! grep -qE '^\s*-\s*Why now:' "$B/areas.md" 2>/dev/null; then
    echo "STOP (pacing): $pb ended under 3 h ago; add '- Why now: <the new input this batch needs that the last one lacked>' to $B/areas.md, or fold the areas into one larger batch" | tee "$B/batch.done"; exit 7; fi
fi
# earlier batches on the same areas: their dispositions go to stage 2; two dry ones in a row need a new fact (exit 5)
PRIOR=$(python3 scripts/candidates.py "$B" --prior "$A" 2>"$B/prior.err") || { echo "$(cat "$B/prior.err")" | tee "$B/batch.done"; exit 5; }
last=$(ls -d scouts/*/roles.txt 2>/dev/null | grep -v "^$B/" | sort | tail -1)
grep -q 'codex=literature' "${last:-/dev/null}" && { L=claude; O=codex; } || { L=codex; O=claude; }
echo "$L=literature $O=observations | areas: $A" > "$B/roles.txt"
[ -s "$B/areas.md" ] && cat "$B/areas.md" >> "$B/roles.txt" || echo "WARN: no $B/areas.md (frontier row behind each area)" >> "$B/roles.txt"
grep -qE '^\s*-\s*Families:' "$B/areas.md" 2>/dev/null || echo "WARN: no '- Families:' line in $B/areas.md: a method batch first lists up to three standard recipe families with their measured rows (PROCESS.md 'Standard families first')" | tee -a "$B/roles.txt" >&2
s=$(python3 scripts/literature.py slice --areas "$A" --out "$B/literature.md") || exit 1
echo "$s"
n=$(echo "$s" | sed -n 's/.*: \([0-9]*\) papers.*/\1/p')
if [ "${n:-0}" = 0 ]; then
  echo "STOP: the literature slice of '$A' has 0 papers -> refresh it with a literature reader or name other areas" | tee "$B/batch.done"
  exit 3
fi
if [ "${n:-0}" -lt 5 ]; then
  echo "STOP: the literature slice of '$A' has only $n papers (< 5): areas are slice keys (short terms, ';'-separated) -> shorter keys, a literature reader, or other areas" | tee "$B/batch.done"
  exit 3
fi
[ "${n:-0}" -lt 10 ] && echo "WARN: only $n papers in the slice (< 10): consider a literature reader first" >> "$B/roles.txt"
# the areas come from the plan both models agreed (user 12-17, 12-19). A CODEX_ONLY co-proposal batch has the user's scope.
if [ -z "${CODEX_ONLY:-}" ]; then
  why=$(python3 scripts/plan.py check scout "$B/areas.md" 2>&1 >/dev/null) || { echo "STOP (plan first): $B/areas.md: $why" | tee "$B/batch.done"; exit 6; }
fi
if [ ! -s "$B/observations.md" ]; then
  cp process/observations.md "$B/observations.md"
  echo "WARN: observations.md copied unordered (the PI did not prepare $B/observations.md)" >> "$B/roles.txt"
fi
F0=process/frontier.md; [ -n "${GAP_SEARCH:-}" ] && F0=                # a gap search brings its own map
python3 scripts/packet.py "$B/pk_$L" CHARTER.md $F0 >/dev/null && cp "$B/literature.md" "$B/pk_$L/"
python3 scripts/packet.py "$B/pk_$O" CHARTER.md $F0 "$B/observations.md" >/dev/null
mkdir -p "$B/pk_$L/process" "$B/pk_$O/process"
for m in $L $O; do python3 scripts/directives.py scout > "$B/pk_$m/directives.md"; done   # the user's rules, whole entries
# a goal-scoped batch: the PI's $B/frontier.md (that goal's rows, rivals, disagreements) replaces the full frontier
[ -s "$B/frontier.md" ] && for m in $L $O; do cp "$B/frontier.md" "$B/pk_$m/process/frontier.md"; done
for m in $L $O; do cp prompts/scout.md "$B/pk_$m/PROMPT.md"; [ -s "$B/areas.md" ] && cp "$B/areas.md" "$B/pk_$m/"; done
echo "Your source: literature. Your areas: $A" >> "$B/pk_$L/PROMPT.md"
echo "Your source: observations. Search the literature in: $A" >> "$B/pk_$O/PROMPT.md"
for m in $L $O; do echo "These areas bind: a gap outside them is discarded unread." >> "$B/pk_$m/PROMPT.md"; done
stage2() { mkdir -p "$B/pk_$1/stage2"; cp prompts/scout_stage2.md "$B/pk_$1/stage2/PROMPT.md"; cp "$2" "$B/pk_$1/stage2/"
  [ -s "$B/leads.md" ] && cp "$B/leads.md" "$B/pk_$1/stage2/"
  for d in $PRIOR; do echo "## $(basename "$(dirname "$d")")"; cat "$d"; echo; done > "$B/pk_$1/stage2/prior_dispositions.md"
  [ -s "$B/pk_$1/stage2/prior_dispositions.md" ] || rm -f "$B/pk_$1/stage2/prior_dispositions.md"; true; }   # the PI's leads: stage 2 only, after the blind first pass
other() { [ "$L" = "$1" ] && echo "$B/observations.md" || echo "$B/literature.md"; }   # the batch's scoped copies
# both stages always run: an empty first pass still gets the second source (12-13: empty seats ended at stage 1)
( cxm "$PWD/$B/pk_codex" "$PWD/$B/codex_1.md" "$PWD/$B/codex_1.jsonl" &&
    stage2 codex "$(other codex)" && cxmr "$PWD/$B/pk_codex" "$PWD/$B/codex.md" "$PWD/$B/codex.jsonl" "$PWD/$B/codex_1.jsonl" ) & P1=$!
if [ -n "${CODEX_ONLY:-}" ]; then          # a PI candidate's independent Codex co-proposal (PROCESS.md "PI leads and candidates")
  printf '```gaps\ngaps: []\n```\nclaude seat not run (CODEX_ONLY)\n' > "$B/claude.md"; P2=
else
( cl "$PWD/$B/pk_claude" "$PWD/$B/claude_1.md" "$PWD/$B/claude_1.json" &&
    stage2 claude "$(other claude)" && clr "$PWD/$B/pk_claude" "$PWD/$B/claude.md" "$PWD/$B/claude.json" "$PWD/$B/claude_1.json" ) & P2=$!
fi
# Gemini: a third scout from outside the field, one call with both sources (user 12-19); off, not installed, out of quota or failed: the batch goes on
P3=; if [ -z "${CODEX_ONLY:-}" ] && [ -s prompts/scout_onecall.md ] && gcap scout check >/dev/null 2>&1; then G=$B/pk_gemini
  python3 scripts/packet.py "$G" CHARTER.md $F0 >/dev/null && mkdir -p "$G/process" && cp "$B/literature.md" "$B/observations.md" "$G/"
  [ -s "$B/frontier.md" ] && cp "$B/frontier.md" "$G/process/frontier.md"; [ -s "$B/areas.md" ] && cp "$B/areas.md" "$G/"
  python3 scripts/directives.py scout > "$G/directives.md"; cp prompts/scout.md "$G/rules1.md"; cp prompts/scout_stage2.md "$G/rules2.md"
  for d in $PRIOR; do echo "## $(basename "$(dirname "$d")")"; cat "$d"; echo; done > "$G/prior_dispositions.md"; [ -s "$G/prior_dispositions.md" ] || rm -f "$G/prior_dispositions.md"
  { cat prompts/scout_onecall.md; echo; echo "Your areas: $A"; } > "$G/PROMPT.md"
  ( gm "$PWD/$G" "$PWD/$B/gemini.md" "$PWD/$B/gemini.json" scout 2> "$B/gemini.err" &&
      python3 -c 'import sys; sys.path.insert(0, "scripts"); import candidates as c; sys.exit(0 if isinstance(c.block(open(sys.argv[1]).read(), "gaps"), dict) else 1)' "$B/gemini.md" 2>> "$B/gemini.err" ||
      { [ -s "$B/gemini.md" ] && mv "$B/gemini.md" "$B/gemini.refused.md"; false; } ) & P3=$!
fi
GEM="off"; if [ -n "$P3" ]; then wait $P3 && GEM=ok || GEM="skipped ($(tail -1 "$B/gemini.err" 2>/dev/null | cut -c1-120))"; fi
wait $P1 || touch "$B/codex.FAILED"; [ -z "$P2" ] || wait $P2 || touch "$B/claude.FAILED"
[ -s "$B/codex.md" ] || touch "$B/codex.FAILED"; [ -s "$B/claude.md" ] || touch "$B/claude.FAILED"
# a seat that ran both stages and proposed nothing is said aloud (12-14: one project's Claude seat was empty 8 times running)
EMPTY=; for m in codex claude; do [ -e "$B/$m.FAILED" ] || [ "$m" = claude -a -n "${CODEX_ONLY:-}" ] && continue
  python3 -c 'import sys; sys.path.insert(0, "scripts"); import candidates as c; g = c.block(open(sys.argv[1]).read(), "gaps"); sys.exit(1 if not (g or {}).get("gaps") else 0)' "$B/$m.md" 2>/dev/null || { touch "$B/$m.EMPTY"; EMPTY="$EMPTY $m"; }; done
for m in codex claude gemini; do for f in "$B/${m}_1.md" "$B/$m.md"; do
  [ -s "$f" ] && python3 scripts/literature.py add "$f" --batch "$B" --by $m; done; done
echo "ended $(date +%H:%M): codex $([ -e "$B/codex.FAILED" ] && echo FAILED || echo ok), claude $([ -e "$B/claude.FAILED" ] && echo FAILED || echo ok), gemini $GEM${EMPTY:+; EMPTY (no gap after both stages):$EMPTY -> read its last answer and err file before the next batch}; next: python3 scripts/candidates.py $B" | tee "$B/batch.done"
