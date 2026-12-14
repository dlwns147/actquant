#!/bin/bash
# E-0121 p1d finisher: gridfinal1d = the complete non-S20/S30 cells of p1 (grid/) + JNT-JNT@96 of p1c (grid1c/) + every complete p1d cell (grid1d/);
# the p1 / p1c S20 / S30 rows are NOT used (p1: rows ran out; p1c: invalid, report.md "## probe p1d"). ana121 + tab121 -> results/probes/p1d_tables.md,
# results/grid/ana121_p1d.{json,txt}, results/probes/p1d_vs_p5.md (with the s32 row stats per cell and the p1d GPU-h from the d-* end lines).
X=/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0121; A=/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0121; cd $X
G=$A/gridfinal1d; rm -rf $G; mkdir -p results/grid/p1d results/probes
for m in 96 128 160; do mkdir -p $G/m$m
  for f in $A/grid/m$m/pu_*.jsonl; do case $f in *-S20.jsonl|*-S30.jsonl) continue;; esac; [ "$(wc -l < $f)" = 360 ] && cp $f $G/m$m/; done
  for f in $A/grid1c/m$m/pu_JNT-JNT.jsonl; do [ -f $f ] && [ "$(wc -l < $f)" = 360 ] && cp $f $G/m$m/; done
  for f in $A/grid1d/m$m/pu_*.jsonl; do [ -f $f ] && [ "$(wc -l < $f)" = 360 ] && cp $f $G/m$m/; done
  for f in $A/grid/m$m/timing_*.jsonl; do case $f in *-S20.jsonl|*-S30.jsonl) continue;; esac; cp $f $G/m$m/; done
  cp $A/grid1c/m$m/timing_JNT-JNT.jsonl $G/m$m/ 2>/dev/null; cp $A/grid1d/m$m/timing_*.jsonl $G/m$m/ 2>/dev/null
  mkdir -p results/grid/p1d/logs_m$m; cp $A/grid1d/m$m/logs/*.log results/grid/p1d/logs_m$m/ 2>/dev/null
  for f in $A/grid1d/m$m/pu_*.jsonl; do [ -f $f ] && cp $f results/grid/p1d/m${m}_$(basename $f); done
done
PU=$(ls $G/m*/pu_*.jsonl | paste -s -d,)
python3 code/ana121.py "$PU" items/pilot118.json "$G/m*/timing_*.jsonl" results/grid/ana121_p1d.json > results/grid/ana121_p1d.txt 2>&1 && python3 code/tab121.py results/grid/ana121_p1d.json > results/probes/p1d_tables.md
echo "final121d done: $(ls $G/m*/pu_*.jsonl | wc -l) cells, $(wc -l < results/probes/p1d_tables.md) table lines"
python3 - <<'P'
import json, collections, glob
X='/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0121'; A='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0121'
d=json.load(open(f'{X}/results/grid/ana121_p1d.json')); c=d['cells']; P5={96000000:67.5,128000000:79.4,160000000:83.1}
S={}
for f in glob.glob(f'{A}/grid1d/m*/timing_*.jsonl'):
    for l in open(f):
        r=json.loads(l)
        if r.get('s32'): S[f"{r['arm']}@{int(r['M'])}"]=r['s32']
o=['| cell | rows | acc % | vs PK-fp32 (pt) | vs E-0118 p5 best (pt) | preempted rows | hit_cap | evicted rows | s32 recycles / rows reclaimed / dec_unmapped / dec_dead |','|---|---|---|---|---|---|---|---|---|']
for k,v in sorted(c.items(), key=lambda kv:(int(kv[0].split('@')[1]), kv[0])):
    a,M=k.split('@'); M=int(M); b=c.get(f'PK-fp32@{M}'); s=S.get(f'{a}@{M//10**6}')
    st=f"{s.get('recycles',0)} / {s.get('rows_recycled',0)} / {s.get('dec_unmapped',0)} / {s.get('dec_dead',0)}" if s else '-'
    rel=f"{100*(v['acc']-b['acc']):+.1f}" if b else '-'
    o.append(f"| {a}@{M//10**6} | {v['rows']} | {100*v['acc']:.1f} | {rel} | {100*v['acc']-P5[M]:+.1f} | {v['preempted_rows']} | {v['hit_cap']} | {v['evicted_rows']} | {st} |")
o.append(''); o.append('S20 / S30 cells: p1d rows only (grid1d, dead-slot reclaim). Other cells: p1 (JNT-JNT@96: p1c). E-0118 p5 best state plan (same 120 items x 3 seeds): S20@96 67.5, S20@128 79.4, S30@160 83.1.')
H=0.0; n=0; nf=0
for l in open(f'{A}/jobs_gs15.jsonl'):
    try: j=json.loads(l)
    except Exception: continue
    if j.get('event')=='end' and 'start' in j and str(j['run_id']).startswith('d-'): H+=(j['end']-j['start'])/3600; n+=1; nf+=(j.get('rc',0)!=0)
o.append(f"p1d GPU-h (sum of d-* job start..end in jobs_gs15.jsonl, gs15 RTX PRO 6000): {H:.2f} h over {n} jobs ({nf} with rc != 0).")
open(f'{X}/results/probes/p1d_vs_p5.md','w').write('\n'.join(o)+'\n'); print('\n'.join(o[-2:]))
P
