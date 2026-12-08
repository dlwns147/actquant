#!/bin/bash
# E-0045 finalize: regress_b.py outputs -> results/{per_unit.jsonl, metrics.json, acceptance.json, breakdown.md}; replaces the
# "## Breakdown and outputs" section of report.md with breakdown.md; writes results/finalize.done (run ids used) on success.
#   bash code/finalize.sh          (full run: results/regress/*)
#   bash code/finalize.sh smoke    (smoke: results/smoke/*; no finalize.done, no report edit)
set -eu
E=$(cd "$(dirname "$0")/.." && pwd)
if [ "${1:-}" = smoke ]; then
	python3 ${E}/code/acceptance.py ${E} results/smoke .
	exit 0
fi
OUT=$(python3 ${E}/code/acceptance.py ${E} results regress)
python3 - "$E" <<'EOF'
import re, sys
E = sys.argv[1]
rep = open(f'{E}/report.md').read(); bd = open(f'{E}/results/breakdown.md').read()
new = re.sub(r'(## Breakdown and outputs\n)(.*?)(?=\n## |\Z)', lambda m: m.group(1) + bd, rep, count=1, flags=re.S)
open(f'{E}/report.md', 'w').write(new)
EOF
RUNS=$(echo "$OUT" | grep '^RUNS ' | cut -c6-)
N=$(echo $RUNS | wc -w)
if [ "$N" -ge 21 ]; then
	{ date +%Y-%m-%dT%H:%M:%S; for r in $RUNS; do echo "E-0045-$(echo $r | sed "s/_/-/; s/_/-/; s/_/-/")"; done; } > ${E}/results/finalize.done
	echo "finalize.done written ($N run dirs)"
else
	echo "only $N of 21 run dirs have outputs; finalize.done NOT written"; exit 1
fi
