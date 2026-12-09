set -u
cd /SSD/actquant_rloop/work/rloop; export PATH=/root/bin:$PATH IS_SANDBOX=1 RLOOP_MAX_CALLS_PROJECT=6; source scripts/kit.sh >/dev/null
B=scouts/261209-0512-ie6c
A="per-benchmark search scores for mixed-precision W + KV + pruning allocation of long-context Transformers (Qwen3-8B, Llama-3.1-8B; thesis T-1): what quantity actually drives each benchmark family's accuracy under quantization (retrieval / copy, multi-hop QA, summarization, in-context learning / classification, code) and how to measure it cheaply per configuration without running the benchmark — task-mechanism probes, answer-span vs context-span error, attention-pattern fidelity on task-relevant tokens, decision-boundary statistics, generation-trajectory divergence (outputs change on 20-30% of items while accuracy stays equal); excluding J / JSD reweightings and margin-shift variants (graveyard)"
last=$(ls -d scouts/*/roles.txt 2>/dev/null | sort | tail -1); grep -q 'codex=literature' "${last:-/dev/null}" \
  && { L=claude; O=codex; } || { L=codex; O=claude; }
echo "$L=literature $O=observations | areas: $A | new input: E-0051 closed (output churn 20-30% at equal accuracy), E-0056 / E-0044 closed; T-1 not scouted in the last three batches (jBs9, kyJB, ka85)" > $B/roles.txt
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
