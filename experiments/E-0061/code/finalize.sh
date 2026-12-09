#!/bin/bash
# E-0061 finalize: merge the two GSM8K row files, build per_unit / metrics / tables / outputs / bytes, then
# results/finalize.done with the run ids used. Fails (no .done) when any cell is short of its registered units.
set -e
cd /SSD/actquant_rloop/work/rloop/experiments/E-0061
source code/env61.sh
cat results/full/gsm_a/rows_gsm8k.jsonl results/full/gsm_b/rows_gsm8k.jsonl > results/full/rows_gsm8k.jsonl
python code/finalize61.py --rows results/full --dest results --expect 1
echo "run ids: E-0061-quant-w4-r2 E-0061-quant-w3-r2 E-0061-quant-w2-r2 E-0061-gsm-a-r2 E-0061-gsm-b-r2 E-0061-mkniah-r2 E-0061-mkniah-r3 E-0061-lookup-ppl-r2(lookup8k rows) E-0061-ppl-r3(ppl rows) $(date -Is)" > results/finalize.done
# r1 weights (gates quantized) were kept until finalize (exec_3 brief); their errors stay in results/discarded_r1/qweights/*_meta.json
rm -rf /SSD/actquant_rloop/E-0061/qweights/discarded_r1
cd ../.. && python scripts/score.py experiments/E-0061 --out experiments/E-0061/verdict.json || true
