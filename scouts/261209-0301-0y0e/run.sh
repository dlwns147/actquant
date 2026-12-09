#!/bin/bash
cd /SSD/actquant_rloop/work/rloop
export PATH=/root/bin:$PATH IS_SANDBOX=1 RLOOP_MAX_CALLS_PROJECT=6
source scripts/kit.sh
B=scouts/261209-0301-0y0e; L=claude; O=codex
A="$(sed -n 's/.*areas: \(.*\) | new input.*/\1/p' $B/roles.txt)"
python3 scripts/literature.py slice --areas "$A" --out $B/literature.md
python3 scripts/packet.py $B/litread CHARTER.md > /dev/null; cp $B/literature.md $B/litread/; cp prompts/literature_reader.md $B/litread/PROMPT.md
echo "Areas: $A" >> $B/litread/PROMPT.md
cx "$PWD/$B/litread" "$PWD/$B/litread.md" "$PWD/$B/litread.jsonl" && python3 scripts/literature.py add $B/litread.md --batch $B --by codex
python3 scripts/literature.py slice --areas "$A" --out $B/literature.md
cp process/observations.md $B/observations.md
python3 scripts/packet.py $B/pk_$L CHARTER.md > /dev/null; cp $B/literature.md $B/pk_$L/
python3 scripts/packet.py $B/pk_$O CHARTER.md $B/observations.md > /dev/null
for m in $L $O; do cp prompts/scout.md $B/pk_$m/PROMPT.md; done
echo "Your source: literature. Your areas: $A" >> $B/pk_$L/PROMPT.md
echo "Your source: observations. Search the literature in: $A" >> $B/pk_$O/PROMPT.md
stage2() { mkdir -p $B/pk_$1/stage2; cp prompts/scout_stage2.md $B/pk_$1/stage2/PROMPT.md; cp $2 $B/pk_$1/stage2/; }
nogap() { printf '```gaps\ngaps: []\n```\nfirst pass empty: no stage 2\n' > $B/$1.md; }
( cx "$PWD/$B/pk_codex" "$PWD/$B/codex_1.md" "$PWD/$B/codex_1.jsonl" && if grep -q 'question:' $B/codex_1.md; then stage2 codex $B/literature.md && cxr "$PWD/$B/pk_codex" "$PWD/$B/codex.md" "$PWD/$B/codex.jsonl" "$PWD/$B/codex_1.jsonl"; else nogap codex; fi ) & P1=$!
( cl "$PWD/$B/pk_claude" "$PWD/$B/claude_1.md" "$PWD/$B/claude_1.json" && if grep -q 'question:' $B/claude_1.md; then stage2 claude process/observations.md && clr "$PWD/$B/pk_claude" "$PWD/$B/claude.md" "$PWD/$B/claude.json" "$PWD/$B/claude_1.json"; else nogap claude; fi ) & P2=$!
wait $P1 || touch $B/codex.FAILED; wait $P2 || touch $B/claude.FAILED; [ -s $B/codex.md ] || touch $B/codex.FAILED
for m in codex claude; do for f in $B/${m}_1.md $B/$m.md; do [ -s $f ] && python3 scripts/literature.py add $f --batch $B --by $m; done; done
echo BATCH_DONE
