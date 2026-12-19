"""markdown tables of stage B part 1 from sumS_<plan>.txt. usage: tab163.py results/sumS_{DB7,HX1017,a,b,c,d,G7}.txt > tableB.md"""
import sys, os
plans = [os.path.basename(f)[5:-4] for f in sys.argv[1:]]
data = {}
for f, p in zip(sys.argv[1:], plans):
    w = None; S = 0; d = {}
    for l in open(f):
        if l.startswith('checkpoints'): S = int(l.split()[1])
        elif l.startswith('== width'):
            w = l.split()[2]; nh = int(l.split()[4]) if len(l.split()) > 4 else 0; d[w] = dict(heads=nh)
        elif l.startswith('{') and w: d[w].update(eval(l))
    d['S'] = S; data[p] = d
W = ['2', '3', '4', '6', '8']
def g(p, w, k): return int(data[p].get(w, {}).get(k, 0))
print('### B1a. Resync from identical state (4 items, 24 layers, %d checkpoints t = 0..11, 15-17, 24, 32, 40, 48, 56 and every 64 to 1,984; queue fill and rollover at t < 16 included)\n' % data[plans[0]]['S'])
print('Codes unequal against the frozen reference (E2: packed engine vs reference from identical O + queue), of which explained / unexplained; E1: the packed engine\'s own pre-encode tile through the reference fit.\n')
print('| plan | width | heads | codes (4 items x ckpts x 16,384 x heads) | E2 codes unequal | E2 unexplained | E2 col factors unequal | E2 row units unequal | E1 codes unequal | E1 unexplained |')
print('|---|---|---|---|---|---|---|---|---|---|')
for p in plans:
    for w in W:
        if w not in data[p]: continue
        h = data[p][w]['heads']; tot = h * 4 * data[p]['S'] * 16384
        print(f"| {p} | {w} | {h} | {tot:,} | {g(p,w,'e2_code'):,} | {g(p,w,'e2_code_unexpl') + g(p,w,'e2_row_unexpl') + g(p,w,'e2_col_unexpl')} | {g(p,w,'e2_col'):,} | {g(p,w,'e2_row'):,} | {g(p,w,'e1_code'):,} | {g(p,w,'e1_code_unexpl') + g(p,w,'e1_row_unexpl') + g(p,w,'e1_col_unexpl')} |")
print('\n### B1b. Queue after the step (bytes of all 8 slots of both factors; scales)\n')
print('| plan | width | queue bytes unequal (P+V) | queue scales unequal | decoded O elements unequal after the step | layer output bf16 unequal | > 1 bf16 ulp |')
print('|---|---|---|---|---|---|---|')
for p in plans:
    for w in W:
        if w not in data[p]: continue
        print(f"| {p} | {w} | {g(p,w,'q_bytes_P') + g(p,w,'q_bytes_V'):,} | {g(p,w,'q_scale'):,} | {g(p,w,'state_neq'):,} | {g(p,w,'o_neq'):,} | {g(p,w,'o_gt1ulp'):,} |")
print('\n### B1c. Classification totals (all widths) and the fp8 queue classes\n')
print('| plan | queue bytes unequal, slots 0-6 (explained / unexplained) | queue scales unequal, slots 0-6 (unexpl.) | slot 7 = fp8(beta k) bytes unequal (unexpl.) | slot 7 scales unequal (unexpl.) | prompt end: codes / row units / col factors unequal (unexpl.) | tile entries beyond bound, not in an R_0-byte row |')
print('|---|---|---|---|---|---|---|')
for p in plans:
    q = data[p].get('cls_q', {}); q7 = data[p].get('cls_q7', {}); pe = data[p].get('prompt_end', {}); pc = data[p].get('prompt_end_cls', {})
    tb = sum(int(data[p].get(w, {}).get('tile_beyond_bound', 0)) for w in W)
    print(f"| {p} | {int(q.get('byte_mis',0))} / {int(q.get('byte_unexpl',0))} | {int(q.get('scale_mis',0)):,} ({int(q.get('scale_unexpl',0))}) | {int(q7.get('byte_mis',0)):,} ({int(q7.get('byte_unexpl',0))}) | {int(q7.get('scale_mis',0)):,} ({int(q7.get('scale_unexpl',0))}) | {int(pe.get('code',0))} / {int(pe.get('row',0))} / {int(pe.get('col',0))} ({int(pc.get('code_unexpl',0)) + int(pc.get('row_unexpl',0)) + int(pc.get('col_unexpl',0))}) | {tb} |")
print('\n### B1d. One chain per layer and item over 2,048 steps (free running: the reference keeps its own O and queue from the repository prompt-end encode)\n')
print('Packed state and queue against the reference chain at t = 1 (first), t = 1,024 (mid) and t = 1,984 (last); sums over layers and 4 items. Counts of unequal values; queue fill counter unequal (all t): see last column.\n')
print('| plan | width | codes first / mid / last | row units first / mid / last | col factors first / mid / last | queue bytes first / mid / last | queue scales first / mid / last | fill counter unequal (all ckpts) |')
print('|---|---|---|---|---|---|---|---|')
for p in plans:
    for w in W:
        if w not in data[p]: continue
        f = lambda k: ' / '.join(f"{g(p,w,k + s):,}" for s in ('_t_first', '_t_mid', '_t_last'))
        print(f"| {p} | {w} | {f('ch_code')} | {f('ch_row')} | {f('ch_col')} | {f('ch_q_bytes')} | {f('ch_q_scale')} | {g(p,w,'ch_qfill_neq_t_first') + g(p,w,'ch_qfill_neq_t_mid') + g(p,w,'ch_qfill_neq_t_last')} |")
