#!/bin/bash
# idea_cycle.sh <id>: the calls of one idea cycle (PROCESS.md "Step 1: Idea cycle"), from the evidence to the trial text. No decisions.
# kit.sh `idea` / `idea_again` start it in the background. It writes process/ideas/<id>/cycle.done at the end. Run it again after a
# failure: a step whose answer exists is kept.
set -u
cd "$(dirname "$0")/.." && [ -f CHARTER.md ] || { echo "run from a project" >&2; exit 2; }
source scripts/kit.sh
I=$1; D=process/ideas/$I; A=$PWD/$D; export CL_ROOT=$PWD
py() { python3 scripts/idea.py "$@"; }
stop() { echo "STOPPED at $1: read $D/*.err and the call records; run again: idea_go $I" | tee "$D/cycle.done"; exit 1; }
rm -f "$D/cycle.done"
if [ ! -s "$D/evidence.md" ]; then                   # Sonnet collects, sol checks every number at its source
  py pack "$I" evidence && { [ -s "$D/evidence_draft.md" ] || cls "$A/pk_evidence" "$A/evidence_draft.md" "$A/evidence.json"; } || stop evidence
  py pack "$I" check && cxm "$A/pk_check" "$A/evidence.md" "$A/evidence.jsonl" || { rm -f "$D/evidence.md"; stop "the evidence check"; }
fi
RND=round1; case "$I" in *-2) RND=round2;; esac       # Gemini reachable now? else its angle goes to Opus's second remedy
if ! gcap idea_author check 1 "$RND" >/dev/null 2>&1 || ! [ -x "$GEMINI" ] || ! timeout 20 "$GEMINI" login --status >/dev/null 2>&1; then
  export KIT_NO_GEMINI=1; echo "no Gemini author ($RND: off, capped, not installed or not logged in)" >> "$D/gemini.skip"; fi
[ -s "$D/claude.md" ] && [ -s "$D/codex.md" ] || { py pack "$I" author || stop packing; }
author() { # <claude|codex> <first call> <resume>: causes, then remedies in the same thread (a fresh call when it cannot be resumed)
  local m=$1 x=$4; [ -s "$D/$m.md" ] && return 0
  [ -s "$D/${m}_1.md" ] || "$2" "$A/pk_$m" "$A/${m}_1.md" "$A/${m}_1.$x" || return 1
  py pack "$I" invent "$m" || return 1
  "$3" "$A/pk_$m" "$A/$m.md" "$A/$m.$x" "$A/${m}_1.$x" || "$2" "$A/pk_$m/stage2" "$A/$m.md" "$A/$m.$x" || return 1
  local why; why=$(py remedies "$I" "$m" 2>&1) && return 0         # a wrong form goes back to the same thread once
  mkdir -p "$D/pk_$m/fix"; cp "$D/$m.$x" "$D/${m}_0.$x"
  printf '%s\n' "The script that reads your \`\`\`remedies block refused it: $why" "Give your whole answer again with exactly that corrected." > "$D/pk_$m/fix/PROMPT.md"
  "$3" "$A/pk_$m" "$A/$m.md" "$A/$m.$x" "$A/${m}_0.$x" fix/PROMPT.md && py remedies "$I" "$m" || { rm -f "$D/$m.md"; return 1; }; }
author claude cl clr json & P1=$!; author codex cx cxr jsonl & P2=$!
P3=""
if [ ! -s "$D/gemini.md" ] && [ -s "$D/pk_gemini/PROMPT.md" ] && [ -z "${KIT_NO_GEMINI:-}" ]; then
  ( gm "$A/pk_gemini" "$A/gemini.md" "$A/gemini.json" idea_author "$RND" && py remedies "$I" gemini || rm -f "$D/gemini.md" ) & P3=$!
fi
wait $P1; r1=$?; wait $P2; r2=$?
[ -z "$P3" ] || wait $P3 || true                     # optional low-frequency Gemini seat: cap/failure never stalls the cycle
[ $r1 = 0 ] && [ $r2 = 0 ] || stop "the authors (claude $r1, codex $r2)"
if [ ! -s "$D/select.md" ]; then                     # the selectors take turns (user 12-20): sol, Sonnet (Gemini out for now); one not reachable -> the next
  py pack "$I" select || stop "a remedies block (delete that author's answer to ask again)"
  rm -f "$D/select.jsonl" "$D/select.json" "$D/selector.json"; SEL=""; SKIP=""
  for w in $(py selector "$I"); do
    idea_sel "$A/pk_select" "$w" "$A/select.md" && { SEL=$w; break; }
    SKIP="$SKIP$w rc $?; "; rm -f "$D/select.md" "$D/select.jsonl" "$D/select.json"
  done
  [ -n "$SEL" ] || stop "selection (every selector failed: $SKIP)"
  py selector "$I" --used "$SEL" --skipped "$SKIP"
fi
SEL=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["used"])' "$D/selector.json" 2>/dev/null || echo sol)
R=$D/select.json; [ "$SEL" = sol ] && R=$D/select.jsonl
for _try in 1 2; do                                  # a form the script refuses goes back to the same selector (up to 2 returns)
  why=$(py valid "$I" 2>&1) && break
  mkdir -p "$D/pk_select/fix"; cp "$R" "${R%.*}_${_try}.${R##*.}" || break
  printf '%s\n' "The script that reads your \`\`\`selection block refused it: $why" "Give your whole answer again with every listed issue corrected." > "$D/pk_select/fix/PROMPT.md"
  idea_sel "$A/pk_select" "$SEL" "$A/select.md" "$PWD/${R%.*}_${_try}.${R##*.}" fix/PROMPT.md || break
done
if ! py valid "$I" >/dev/null 2>&1; then
  if [ -s "$D/select_before_appeal.md" ] && [ -s "$D/select_before_appeal.${R##*.}" ]; then
    cp "$D/select_before_appeal.md" "$D/select.md"; cp "$D/select_before_appeal.${R##*.}" "$R"
    py trial "$I" >/dev/null 2>&1 || true
    stop "the appeal selection's form (restored pre-appeal selection)"
  fi
  rm -f "$D/select.md"; stop "the selection's form"
fi
py trial "$I" || stop "the trial text"
if [ -s "$D/trial.md" ]; then echo "ended: next: python3 scripts/idea.py brief $I experiments/<E>/calls/exec_pN.PROMPT.md <operations.md>, then ex" | tee "$D/cycle.done"
else echo "ended: every remedy was excluded (reasons in $D/select.md): the plan's branch for it, or a new plan" | tee "$D/cycle.done"; fi
