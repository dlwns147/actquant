#!/bin/bash
# E-0045 long-context grid (rev 1-2): pull gs15 outputs, summarise every run dir present with compare_longctx.py, write
# results/longctx/finalize.done listing the run dirs used (finalize.partial while some are missing). Pairs: gs15 RTXPro6000 tf5 vs L40S tf4 FA2 (the FA2 reference) and
# L40S tf5 sdpa vs L40S tf4 FA2 (same GPU, stack only), per model. Missing dirs are skipped and listed.
set -u
E=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0045; L=$E/results/longctx; cd $E
bash /login2-data/leesangjun/SJ/actquant/rloop/tools/gs15/pull.sh E-0045 || echo "pull failed"
used=(); missing=()
for m in llama qwen3; do
	g=$L/gs15_tf5_$m; f=$L/L40S_tf4fa2_$m; s=$L/L40S_tf5sdpa_$m
	for d in $g $f $s; do [ -s $d/rows.jsonl ] && used+=($d) || missing+=($d); done
	[ -s $g/rows.jsonl ] && python3 code/compare_longctx.py $L/cmp_gs15_$m.json gs15=$g > $L/cmp_gs15_$m.txt
	[ -s $g/rows.jsonl ] && [ -s $f/rows.jsonl ] && python3 code/compare_longctx.py $L/cmp_gs15_vs_L40Sfa2_$m.json l40s_fa2=$f gs15_tf5=$g --ref l40s_fa2 --cmp gs15_tf5 > $L/cmp_gs15_vs_L40Sfa2_$m.txt
	[ -s $s/rows.jsonl ] && [ -s $f/rows.jsonl ] && python3 code/compare_longctx.py $L/cmp_L40S_tf5_vs_fa2_$m.json l40s_fa2=$f l40s_tf5=$s --ref l40s_fa2 --cmp l40s_tf5 > $L/cmp_L40S_tf5_vs_fa2_$m.txt
done
out=$L/finalize.done; [ ${#missing[@]} -gt 0 ] && out=$L/finalize.partial  # .done only when every run dir is present
{ echo "finalized $(date +%FT%T)"; printf 'used %s\n' "${used[@]}"; [ ${#missing[@]} -gt 0 ] && printf 'missing %s\n' "${missing[@]}"; } > $out
cat $out
