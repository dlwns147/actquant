# the RULER preflight items are E-0168 smoke items (seed 106106, non-verdict): score them with the E-0106 item files (E169_RULER_ITEMS pointing nowhere), not the fresh E-0169 cell files
source /SSD/actquant_rloop/E-0170/code/env170e.sh
cd /SSD/actquant_rloop/E-0170/preflight/score
for a in quad iid; do E169_RULER_ITEMS=/nonexistent python /SSD/actquant_rloop/E-0169/p3/score169.py ${a}_pf_ruler.jsonl --task ruler --out pu_${a}_pf_ruler.jsonl > ${a}_pf_ruler.score.log 2>&1; cat pu_${a}_pf_ruler.jsonl | cut -c1-300; done
