set -u
cd /SSD/actquant_rloop/work/rloop; export PATH=/root/bin:$PATH IS_SANDBOX=1 RLOOP_MAX_CALLS_PROJECT=6; source scripts/kit.sh >/dev/null
B=scouts/261209-0358-kyJB
A="weight-precision allocation in hybrid Gated-DeltaNet + attention models (Qwen3.5-2B) under a byte cap, judged per benchmark (thesis T-4 with T-1): which layer types (GDN in_proj q/k/v, gates, out_proj, conv1d, attention projections, MLP) set accuracy on retrieval vs reasoning vs long-context QA, cheap per-benchmark sensitivity scores for hybrid weights (output-level margins, Fisher / Hessian traces, activation-outlier statistics) and whether they rank allocations the way the benchmarks do, against published hybrid / Mamba weight quantizers (Quamba, QuaRot-style rotation on SSMs, MambaQuant, hybrid PTQ)"
last=$(ls -d scouts/*/roles.txt 2>/dev/null | sort | tail -1); grep -q 'codex=literature' "${last:-/dev/null}" \
  && { L=claude; O=codex; } || { L=codex; O=claude; }
echo "$L=literature $O=observations | areas: $A | new input: jBs9 adopted 0 (length areas spent), E-0051 closed; hybrid weight-allocation scores not scouted in the last three batches" > $B/roles.txt
python scripts/literature.py slice --areas "$A" --out $B/literature.md
python scripts/packet.py $B/pk_$L CHARTER.md; cp $B/literature.md $B/pk_$L/
# $B/observations.md: process/observations.md newest first; lines of families the last two batches proposed or
# adopted move to the end (a fresh contradiction of them stays on top); never drop a line
cp process/observations.md $B/observations.md
python scripts/packet.py $B/pk_$O CHARTER.md $B/observations.md
for m in $L $O; do cp prompts/scout.md $B/pk_$m/PROMPT.md; done
echo "Your source: literature. Your areas: $A" >> $B/pk_$L/PROMPT.md
echo "Your source: observations. Search the literature in: $A" >> $B/pk_$O/PROMPT.md
stage2() { mkdir $B/pk_$1/stage2; cp prompts/scout_stage2.md $B/pk_$1/stage2/PROMPT.md; cp $2 $B/pk_$1/stage2/; }
nogap() { printf '```gaps\ngaps: []\n```\nfirst pass empty: no stage 2\n' > $B/$1.md; }
( cx "$PWD/$B/pk_codex" "$PWD/$B/codex_1.md" "$PWD/$B/codex_1.jsonl" && if grep -q 'question:' $B/codex_1.md; then \
    stage2 codex $([ $L = codex ] && echo process/observations.md || echo $B/literature.md) \
    && cxr "$PWD/$B/pk_codex" "$PWD/$B/codex.md" "$PWD/$B/codex.jsonl" "$PWD/$B/codex_1.jsonl"; else nogap codex; fi ) & P1=$!
( cl "$PWD/$B/pk_claude" "$PWD/$B/claude_1.md" "$PWD/$B/claude_1.json" && if grep -q 'question:' $B/claude_1.md; then \
    stage2 claude $([ $L = claude ] && echo process/observations.md || echo $B/literature.md) \
    && clr "$PWD/$B/pk_claude" "$PWD/$B/claude.md" "$PWD/$B/claude.json" "$PWD/$B/claude_1.json"; else nogap claude; fi ) & P2=$!
wait $P1 || touch $B/codex.FAILED; wait $P2 || touch $B/claude.FAILED; [ -s $B/codex.md ] || touch $B/codex.FAILED
for m in codex claude; do for f in $B/${m}_1.md $B/$m.md; do [ -s $f ] && python scripts/literature.py add $f --batch $B --by $m; done; done
