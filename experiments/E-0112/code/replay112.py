"""E-0112 CPU byte replay. python3 replay112.py  -> ../results/table.md, table.json
Requests (arm rows E-0108 gs15: math_scores.jsonl 400 MATH items/arm, zebra_scores.jsonl 100/arm) arrive in item order + 3 random orders.
Each request lives n_gen decode steps; fixed batch slots; admitted when slots free AND reservation fits the KV pool.
Reservation = bytes at the request's peak length (res=oracle: prompt+n_gen, the optimistic upper bound; res=cap: prompt+16384).
Policies: A fp32 state+KV3 (rows K) | B GGA+PW from start+KV3 (rows K3S5) | C fp32, all running converted to GGA+PW when the next
request is blocked, switch cost 0 (rows K3S5 for converted, K otherwise) | D PM-KVQ-style progressive KV (4b<=4K,3b<=8K,2b above; held
bytes counted at the stage of the peak length = conservative pre-compaction not modelled) + fp32 (no rows: accuracy n/a)."""
import json, random, sys, os, numpy as np
R = '/login2-data/leesangjun/SJ/actquant/rloop/experiments/'
NL, NKV, D, G = 8, 4, 256, 128
def kv_bytes(b, L, held=False):  # copied from E-0108 joint108.py
    if b == 16: return NL * NKV * 2 * D * 2 * L
    t = ((L - G) // G) * G if held else (L // G) * G
    t = max(t, 0)
    return NL * NKV * 2 * (D * t * b // 8 + 8 * t + D * (L - t) * 2)
ST32, STC = 50_331_648, 9_088_000   # E-0108 ST: fp32 state, GGA+PW state
GiB = 2**30
TOTAL, OVER = 96.0, 21.2  # OVER: E-0098 exec_7 B=1 whole-engine peak (weights + workspace, A3/S2/S3/S4 20.8-21.2 GiB); real pool = 74.8 GiB
def pm_bytes(L):  # progressive: 4b first 4096 tokens, 3b next, 2b beyond 8192 (per-token bits by position)
    def seg(b, lo, hi):
        n = max(0, min(L, hi) - lo); return n * NL * NKV * 2 * (D * b / 8 + 8 * 1)  # per-token codes + scale/zero amortised
    return seg(4, 0, 4096) + seg(3, 4096, 8192) + seg(2, 8192, 10**9)
def load():
    out = {'math': {}, 'zebra': {}}
    for l in open(R + 'E-0108/results/gs15/analysis/math_scores.jsonl'):
        r = json.loads(l); out['math'].setdefault(r['arm'], {})[r['key']] = (r['L'] - r['n_gen'], r['n_gen'], r['correct'])
    for l in open(R + 'E-0108/results/gs15/zebra_prod/zebra_scores.jsonl'):
        r = json.loads(l); out['zebra'].setdefault(r['arm'], {})[r['id']] = (r['n_in'], r['n_gen'], r['cell_acc'])
    return out
def peakL(nin, ng, res): return nin + (16384 if res == 'cap' else ng)
def replay(reqs, pol, pool, slots, res):
    """reqs: list of (nin, ng_K, ng_S, accK, accS); returns mean/max conc, steps, acc"""
    # request length: policy A/D use K rows, B uses K3S5 rows; C: lengths from K rows until converted (approx: K lengths), acc K3S5 if converted
    run = []  # [end_step, reserved_bytes, idx, compact]
    t = 0; q = 0; n = len(reqs); used = 0; conc = []; conv = set(); finish = 0
    def reserve(i, compact):
        nin, ngK, ngS, _, _ = reqs[i]
        ng = ngS if pol == 'B' else ngK
        L = peakL(nin, ng, res)
        if pol == 'D': return pm_bytes(L) + ST32
        return kv_bytes(3, L) + (STC if compact else ST32)
    while q < n or run:
        while q < n and len(run) < slots:
            comp = pol == 'B'
            b = reserve(q, comp)
            if pol == 'C' and used + b > pool and run:
                for r in run:
                    if not r[3]: used -= ST32 - STC; r[1] -= ST32 - STC; r[3] = True; conv.add(r[2])
            if used + b > pool and run: break
            nin, ngK, ngS, _, _ = reqs[q]
            ng = ngS if pol == 'B' else ngK
            run.append([t + max(ng, 1), b, q, comp and pol != 'A']); used += b
            if pol == 'B': conv.add(q)
            q += 1
        if not run: raise RuntimeError('single request exceeds pool')
        conc.append(len(run))
        nxt = min(r[0] for r in run); k = nxt - t  # jump to next completion; conc constant meanwhile
        conc.extend([len(run)] * (k - 1)) if k > 1 else None
        t = nxt
        for r in [r for r in run if r[0] <= t]: used -= r[1]; run.remove(r)
    acc = np.mean([reqs[i][4] if (i in conv) else reqs[i][3] for i in range(n)]) if pol != 'D' else float('nan')
    return float(np.mean(conc)), max(conc), t, acc
def main():
    d = load(); rows = []; orders = 4
    pools = [1, 2, 4, 8, 16, 32, TOTAL - OVER]
    for bench in ('math', 'zebra'):
        K, S = d[bench]['K'], d[bench]['K3S5']; keys = sorted(set(K) & set(S))
        base = [(K[k][0], K[k][1], S[k][1], K[k][2], S[k][2]) for k in keys]
        for slots in (64, 512):
            for res in ('oracle', 'cap'):
                for pg in pools:
                    for pol in 'ABCD':
                        out = []
                        for o in range(orders):
                            idx = list(range(len(base)))
                            if o: random.Random(o).shuffle(idx)
                            out.append(replay([base[i] for i in idx], pol, pg * GiB, slots, res))
                        a = np.array(out)
                        rows.append(dict(bench=bench, slots=slots, res=res, pool=pg, pol=pol, n=len(base), mean_conc=a[:, 0].mean(), max_conc=int(a[:, 1].max()), steps=a[:, 2].mean(), acc=a[:, 3].mean()))
    json.dump(rows, open(R + 'E-0112/results/table.json', 'w'), indent=1)
    L = ['# E-0112 byte replay (CPU). Pool = 96 GiB - %.1f GiB (weights+workspace, E-0098 exec_7 B=1 peak) = %.1f GiB; smaller pools = memory pressure sweep.' % (OVER, TOTAL - OVER),
         'Policies: A fp32+KV3 | B GGA+PW from start+KV3 | C fp32 then GGA+PW when blocked (switch cost 0) | D PM-KVQ-style progressive KV+fp32 (acc n/a). Mean over item order + 3 random orders; steps = decode steps to finish all.', '']
    for bench in ('math', 'zebra'):
        for slots in (64, 512):
            for res in ('oracle', 'cap'):
                L += [f'### {bench}, slots {slots}, reservation {res}', '| pool GiB | policy | mean conc | max conc | steps | acc (all requests) |', '|---|---|---|---|---|---|']
                for r in rows:
                    if (r['bench'], r['slots'], r['res']) == (bench, slots, res):
                        L.append(f"| {r['pool']:.1f} | {r['pol']} | {r['mean_conc']:.2f} | {r['max_conc']} | {r['steps']:.0f} | {r['acc']:.3f} |")
                L.append('')
    # decision
    gain = []
    for r in rows:
        if r['pol'] in 'BC':
            a = [x for x in rows if x['pol'] == 'A' and (x['bench'], x['slots'], x['res'], x['pool']) == (r['bench'], r['slots'], r['res'], r['pool'])][0]
            if r['max_conc'] > a['max_conc'] or r['mean_conc'] > a['mean_conc'] + 0.05: gain.append((r['bench'], r['slots'], r['res'], r['pool'], r['pol'], a['mean_conc'], r['mean_conc'], a['max_conc'], r['max_conc'], a['steps'], r['steps']))
    L += ['## PARK decision data', 'Cells where B or C admit more than A (mean conc +0.05 or higher max):', '| bench | slots | res | pool | pol | A mean | pol mean | A max | pol max | A steps | pol steps |', '|---|---|---|---|---|---|---|---|---|---|---|']
    for g in gain: L.append('| %s | %d | %s | %.1f | %s | %.2f | %.2f | %d | %d | %.0f | %.0f |' % g)
    L.append(f'\nExtra admission: {"YES" if gain else "NO"} ({len(gain)} cells).')
    open(R + 'E-0112/results/table.md', 'w').write('\n'.join(L))
main()
