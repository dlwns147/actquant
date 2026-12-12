"""E-0108 joint KV x state analysis (prereg "Analysis per length bin"). tf5 env (cd $TF5), CPU.
  python joint108.py --math <exec_17 prod dir> --ruler <run108 rows dir> --out <dir> [--arms A0,R,K,K2,S5,K3S5,K2S5] [--tag t]
MATH rows: E-0098 exec_17 production (<arm>_{short200,e90}.jsonl), scored with E-0087 finalize87.score(row, 16384, tok) (as score98v / E-0100);
  bins by A0's generated length of the same item: <4K, 4-8K, 8-16K, cap (A0 did not stop within 16,384). L = prompt + own generated length (<= 16,384).
RULER rows: run108 output, scored by score108 (official scorer); bins = 8K / 16K / 32K (4 tasks x 50 items); L = input length.
Bytes per sequence at L (MB = 1e6 B):
  KV (prereg formula) = 8 attention layers x 4 KV heads x (K + V): t = 128 floor(L / 128) tokens at b bits (256 t b / 8 B per head and role) +
  g128 scale / zero (2 bf16 per 128 values: 8 t B per head and role) + bf16 window L - t (< 128 tokens); A0 = bf16 for all L.
  KV (runner-held) = the same with t = 128 floor((L - 128) / 128) (t_pack / KIVI residual: the last 128-255 tokens bf16), reported alongside.
  state = 50,331,648 B fp32 or 9,088,000 B GGA+PW (codes + aux + PW queue).
Per bin and cell: n, accuracy and mean bytes over the items every listed arm has (paired set; also each arm's own-n accuracy). Pareto front
over the cells; best cell per budget on an MB grid; paired bootstrap (10,000, finalize87.paired) for every adjacent pair on the front.
Writes <out>/joint108<tag>.md / .json, <out>/fig_<bench><tag>.png, <out>/math_scores.jsonl (cache)."""
import argparse, collections, json, math, os, sys
import numpy as np
sys.path[:0] = ['/SSD/actquant_rloop/work/rloop/experiments/E-0087/code', '/SSD/actquant_rloop/work/rloop/experiments/E-0074/code',
                '/SSD/actquant_rloop/work/rloop/experiments/E-0068/code', os.path.dirname(os.path.abspath(__file__))]
import finalize87 as F

ARMS = ['A0', 'R', 'K', 'K2', 'S5', 'K3S5', 'K2S5']
KVB = dict(A0=16, R=4, K=3, K2=2, S5=4, K3S5=3, K2S5=2)
ST = dict(A0=50_331_648, R=50_331_648, K=50_331_648, K2=50_331_648, S5=9_088_000, K3S5=9_088_000, K2S5=9_088_000)
NL, NKV, D, G = 8, 4, 256, 128
CAP = 16384
MB_GRID = [15, 20, 25, 30, 40, 50, 60, 70, 80, 100, 125, 150, 200, 250, 300, 400, 500, 750, 1000, 1500]


def kv_bytes(b, L, held=False):
    if b == 16: return NL * NKV * 2 * D * 2 * L
    t = ((L - G) // G) * G if held else (L // G) * G
    t = max(t, 0)
    return NL * NKV * 2 * (D * t * b // 8 + 8 * t + D * (L - t) * 2)


def nbytes(arm, L, held=False): return kv_bytes(KVB[arm], L, held) + ST[arm]


def math_rows(P, arms, cache):
    from transformers import AutoTokenizer
    C = {}
    if os.path.exists(cache):
        for l in open(cache): r = json.loads(l); C[(r['arm'], r['key'], r['n_tokens'])] = r
    tok = None; R = {}; new = []
    for a in arms:
        for s in ('short200', 'e90'):
            fn = f'{P}/{a}_{s}.jsonl'
            if not os.path.exists(fn): continue
            for l in open(fn):
                r = json.loads(l); k = f"{s}:{r['id']}"; c = C.get((a, k, r['n_tokens']))
                if c is None:
                    if tok is None: tok = AutoTokenizer.from_pretrained('/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B')
                    sc = F.score(r, CAP, tok); n = min(len(r['gen_ids']), CAP)
                    c = dict(arm=a, key=k, n_tokens=r['n_tokens'], correct=float(sc['correct']), stopped=bool(sc.get('stopped', not r['hit_cap'])),
                             L=r['prompt_len'] + n, n_gen=n, preempted=r.get('preempted', 0)); new.append(c)
                R.setdefault(a, {})[k] = c
    if new:
        with open(cache, 'a') as f:
            for c in new: f.write(json.dumps(c) + '\n')
    return R


def math_bin(c):
    if not c['stopped'] or c['n_gen'] >= CAP: return 'cap'
    n = c['n_gen']
    return '<4K' if n < 4096 else '4-8K' if n < 8192 else '8-16K'


def zebra_rows(d):
    """run108z + score108z rows: correct = cell_acc (primary), value = whole puzzle right; L = prompt + own generated length (<= cap); size = 'r*c'."""
    R = {}
    for l in open(f'{d}/zebra_scores.jsonl'):
        r = json.loads(l); R.setdefault(r['arm'], {})[r['id']] = dict(correct=r['cell_acc'], value=r['value'], parsed=r['parsed'], stopped=not r['hit_cap'],
                                                                      L=r['n_in'] + min(r['n_gen'], CAP), n_gen=min(r['n_gen'], CAP), size=r['size'], preempted=r['preempted'])
    return R


def zebra_size(s):
    r, c = (int(t) for t in s.split('*')); n = r * c
    return 'size<=12' if n <= 12 else 'size 13-20' if n <= 20 else 'size 21-25' if n <= 25 else 'size>=26'


def ruler_rows(d):
    R = {}
    for l in open(f'{d}/scores.jsonl'):
        r = json.loads(l); R.setdefault(r['arm'], {})[f"{r['cell']}:{r['id']}"] = dict(correct=r['score'], L=r['n_in'], bin=r['cell'].split('@')[1].upper(),
                                                                                       task=r['cell'].split('@')[0], preempted=r['preempted'])
    return R


def analyse(R, arms, binof, bins):
    arms = [a for a in arms if a in R]
    res = {}
    for b in bins:
        keys = {a: {k for k, v in R[a].items() if binof(k, v) == b} for a in arms}
        common = set.intersection(*keys.values()) if keys else set()
        cells = {}
        for a in arms:
            if not common: continue
            v = [R[a][k] for k in sorted(common)]
            own = [R[a][k] for k in keys[a]]
            cells[a] = dict(n=len(v), acc=float(np.mean([x['correct'] for x in v])), MB=float(np.mean([nbytes(a, x['L']) for x in v])) / 1e6,
                            MB_held=float(np.mean([nbytes(a, x['L'], True) for x in v])) / 1e6, n_own=len(own),
                            acc_own=float(np.mean([x['correct'] for x in own])) if own else None, mean_L=float(np.mean([x['L'] for x in v])),
                            preempted=sum(1 for x in v if x.get('preempted')))
        front = pareto(cells, 'MB'); front_h = pareto(cells, 'MB_held')
        pairs = []
        for lo, hi in zip(front, front[1:]):
            pr = F.paired({k: R[hi][k]['correct'] for k in common}, {k: R[lo][k]['correct'] for k in common})
            pairs.append(dict(lo=lo, hi=hi, n=pr['n'], diff=pr['diff'], ci=[pr['lo'], pr['hi']]))
        best = {}
        for m in MB_GRID:
            ok = [(c['acc'], -c['MB'], a) for a, c in cells.items() if c['MB'] <= m]
            best[m] = max(ok)[2] if ok else None
        res[b] = dict(n_common=len(common), cells=cells, front=front, front_held=front_h, pairs=pairs, best=best)
    return res


def pareto(cells, key):
    f = [a for a, c in cells.items() if not any((o[key] <= c[key] and o['acc'] >= c['acc'] and (o[key] < c[key] or o['acc'] > c['acc'])) for b, o in cells.items() if b != a)]
    return sorted(f, key=lambda a: cells[a][key])


def md(bench, res, arms):
    L = [f'### {bench}', '', '| bin | n (paired) | ' + ' | '.join(arms) + ' |', '|---|---|' + '---|' * len(arms)]
    for b, r in res.items():
        L.append(f"| {b} | {r['n_common']} | " + ' | '.join((lambda c: f"{c['acc']:.3f} / {c['MB']:.1f} MB" if c else '-')(r['cells'].get(a)) for a in arms) + ' |')
    L += ['', 'accuracy / mean MB per sequence (prereg bytes) over the paired items of the bin. Own-n accuracy (each arm all its rows in the bin):', '',
          '| bin | ' + ' | '.join(arms) + ' |', '|---|' + '---|' * len(arms)]
    for b, r in res.items():
        L.append(f'| {b} | ' + ' | '.join((lambda c: f"{c['acc_own']:.3f} (n {c['n_own']})" if c and c['acc_own'] is not None else '-')(r['cells'].get(a)) for a in arms) + ' |')
    L += ['', '| bin | Pareto front (prereg bytes, low -> high MB) | front with runner-held bytes | adjacent pairs on the front: acc(hi) - acc(lo) [95% paired bootstrap] |', '|---|---|---|---|']
    for b, r in res.items():
        L.append(f"| {b} | {' < '.join(r['front'])} | {' < '.join(r['front_held'])} | " +
                 '; '.join(f"{p['hi']} - {p['lo']}: {p['diff']:+.3f} [{p['ci'][0]:+.3f}, {p['ci'][1]:+.3f}] (n {p['n']})" for p in r['pairs']) + ' |')
    grid = [m for m in MB_GRID if any(r['best'][m] for r in res.values())]
    L += ['', 'best cell (highest paired accuracy with mean MB <= budget):', '', '| budget MB | ' + ' | '.join(res) + ' | changes with length? |', '|---|' + '---|' * len(res) + '---|']
    for m in grid:
        bs = [res[b]['best'][m] or '-' for b in res]
        L.append(f'| {m} | ' + ' | '.join(bs) + f" | {'yes' if len({x for x in bs if x != '-'}) > 1 else 'no'} |")
    return '\n'.join(L)


def fig(bench, res, fn):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig_, ax = plt.subplots(figsize=(7, 4.5))
    for b, r in res.items():
        cs = sorted(r['cells'].items(), key=lambda kv: kv[1]['MB'])
        if not cs: continue
        ln, = ax.plot([c['MB'] for _, c in cs], [c['acc'] for _, c in cs], 'o', alpha=.6)
        fr = [r['cells'][a] for a in r['front']]
        ax.plot([c['MB'] for c in fr], [c['acc'] for c in fr], '-', color=ln.get_color(), label=f"{b} (n {r['n_common']})")
        for a, c in cs: ax.annotate(a, (c['MB'], c['acc']), fontsize=6, xytext=(2, 2), textcoords='offset points')
    ax.set_xscale('log'); ax.set_xlabel('MB per sequence (KV + recurrent state, codec bytes)'); ax.set_ylabel('accuracy')
    ax.set_title(f'E-0108 {bench}: accuracy vs bytes per length bin (line = Pareto front)'); ax.legend(fontsize=8); fig_.tight_layout(); fig_.savefig(fn, dpi=130)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--math', default=''); ap.add_argument('--ruler', default=''); ap.add_argument('--helmet', default=''); ap.add_argument('--chainlog', default=''); ap.add_argument('--zebra', default=''); ap.add_argument('--out', required=True)
    ap.add_argument('--arms', default=','.join(ARMS)); ap.add_argument('--tag', default=''); a = ap.parse_args()
    arms = a.arms.split(','); os.makedirs(a.out, exist_ok=True); out, txt = {}, []
    if a.math:
        R = math_rows(a.math, arms, f'{a.out}/math_scores.jsonl')
        A0 = R['A0']; binof = lambda k, v: math_bin(A0[k]) if k in A0 else None
        res = analyse(R, arms, binof, ['<4K', '4-8K', '8-16K', 'cap']); out['math'] = res
        txt.append(md('MATH (short200 + e90, cap 16,384; bins by A0 generated length)', res, [x for x in arms if x in R]))
        txt.append('rows per arm: ' + ', '.join(f'{x} {len(R[x])}' for x in arms if x in R)); fig('MATH', res, f'{a.out}/fig_math{a.tag}.png')
    if a.ruler:
        R = ruler_rows(a.ruler)
        res = analyse(R, arms, lambda k, v: v['bin'], ['8K', '16K', '32K']); out['ruler'] = res
        txt.append(md('RULER (mk3, vt, cwe, qa2; bins = input length)', res, [x for x in arms if x in R]))
        T = collections.defaultdict(list)
        for x in arms:
            for k, v in R.get(x, {}).items(): T[(v['task'], v['bin'], x)].append(v['correct'])
        tasks = sorted({k[0] for k in T}); L = ['', 'RULER per task (own n):', '', '| task @ bin | ' + ' | '.join(x for x in arms if x in R) + ' |', '|---|' + '---|' * len([x for x in arms if x in R])]
        for t in tasks:
            for b in ('8K', '16K', '32K'):
                L.append(f'| {t} @ {b} | ' + ' | '.join((lambda v: f'{np.mean(v):.2f} ({len(v)})' if v else '-')(T[(t, b, x)]) for x in arms if x in R) + ' |')
        txt.append('\n'.join(L)); fig('RULER', res, f'{a.out}/fig_ruler{a.tag}.png')
    if a.zebra:
        R = zebra_rows(a.zebra); A0 = R['A0']; arms_z = [x for x in arms if x in R]
        res = analyse(R, arms, lambda k, v: math_bin(A0[k]) if k in A0 else None, ['<4K', '4-8K', '8-16K', 'cap']); out['zebra_len'] = res
        txt.append(md('ZebraLogic cell accuracy (100 puzzles, cap 16,384; bins by A0 generated length)', res, arms_z))
        res2 = analyse(R, arms, lambda k, v: zebra_size(A0[k]['size']) if k in A0 else None, ['size<=12', 'size 13-20', 'size 21-25', 'size>=26']); out['zebra_size'] = res2
        txt.append(md('ZebraLogic cell accuracy (bins by puzzle size = rows x columns)', res2, arms_z))
        res3 = analyse(R, arms, lambda k, v: 'all', ['all']); out['zebra_all'] = res3
        txt.append(md('ZebraLogic cell accuracy (all puzzles)', res3, arms_z))
        V = collections.defaultdict(list); P = collections.defaultdict(list); C_ = collections.defaultdict(list)
        for x in arms_z:
            for k, v in R[x].items(): V[x].append(v['value']); P[x].append(v['parsed']); C_[x].append(not v['stopped'])
        txt.append('whole-puzzle value / parsed / hit cap (own n):\n\n| arm | n | value | parsed | hit cap |\n|---|---|---|---|---|\n' +
                   '\n'.join(f'| {x} | {len(V[x])} | {np.mean(V[x]):.3f} | {np.mean(P[x]):.2f} | {np.mean(C_[x]):.2f} |' for x in arms_z))
        fig('ZebraLogic (length bins)', res, f'{a.out}/fig_zebra{a.tag}.png')
    if a.helmet:
        R = ruler_rows(a.helmet)
        res = analyse(R, arms, lambda k, v: v['bin'], ['16K', '32K', '64K']); out['helmet'] = res
        txt.append(md('HELMET (11 judge-free tasks pooled, each item weight 1; bins = input length; mixed metrics: EM / NDCG@10 / accuracy / rougeL)', res, [x for x in arms if x in R]))
        T = collections.defaultdict(list)
        for x in arms:
            for k, v in R.get(x, {}).items(): T[(v['task'], v['bin'], x)].append(v['correct'])
        SMALL = ('he_msmarco', 'he_infbench_mc'); ax_ = [x for x in arms if x in R]
        L = ['', 'HELMET per task (own n; * = small-n task: MS MARCO n 39 at 16K, InfBench-MC n 76 at 16K, read as indicative only):', '',
             '| task @ bin | ' + ' | '.join(ax_) + ' |', '|---|' + '---|' * len(ax_)]
        for t in sorted({k[0] for k in T}):
            for b in ('16K', '32K'):
                L.append(f"| {t}{'*' if t in SMALL else ''} @ {b} | " + ' | '.join((lambda v: f'{np.mean(v):.3f} ({len(v)})' if v else '-')(T[(t, b, x)]) for x in ax_) + ' |')
        # pooled without the two small-n tasks
        R2 = {x: {k: v for k, v in R[x].items() if v['task'] not in SMALL} for x in ax_}
        res2 = analyse(R2, arms, lambda k, v: v['bin'], ['16K', '32K', '64K']); out['helmet_no_small'] = res2
        L += ['', md('HELMET pooled without the small-n tasks (MS MARCO, InfBench-MC)', res2, ax_)]
        txt.append('\n'.join(L)); fig('HELMET', res, f'{a.out}/fig_helmet{a.tag}.png')
    if a.chainlog and os.path.exists(a.chainlog):
        st, dn = {}, {}
        for l in open(a.chainlog):
            p = l.split()
            if len(p) == 4 and p[0] == 'ARM': st[(p[1], p[2])] = int(p[3])
            if len(p) == 4 and p[0] == 'ARMDONE': dn[(p[1], p[2])] = int(p[3])
        import time as _t
        L = ['', 'HELMET chain wall time per arm and length (min):', '', '| arm | 16k | 32k |', '|---|---|---|']
        for x in ARMS: L.append(f'| {x} | ' + ' | '.join((f'{(dn[(x, l)] - st[(x, l)]) / 60:.1f}' if (x, l) in dn else ('running' if (x, l) in st else '-')) for l in ('16k', '32k')) + ' |')
        done = [dn[k] - st[k] for k in dn]; n_left = 14 - len(dn)
        if done and n_left:
            per = {l: [dn[k] - st[k] for k in dn if k[1] == l] for l in ('16k', '32k')}
            rem = sum((np.mean(per[l]) if per[l] else (np.mean(per['16k']) * 2.2 if per['16k'] else 0)) for l in ('16k', '32k') for x in ARMS if (x, l) not in dn)
            L.append(f"\nexpected end of the chain: {_t.strftime('%Y-%m-%d %H:%M', _t.localtime(max(list(st.values()) + list(dn.values())) + rem))} (latest event + mean time of finished runs of the same length; 32k before any finished = 2.2 x 16k)")
        elif not n_left: L.append('\nchain finished: ' + _t.strftime('%Y-%m-%d %H:%M', _t.localtime(max(dn.values()))))
        txt.append('\n'.join(L))
    open(f'{a.out}/joint108{a.tag}.md', 'w').write('\n\n'.join(txt) + '\n'); json.dump(out, open(f'{a.out}/joint108{a.tag}.json', 'w'), indent=1, default=str)
    print('\n\n'.join(txt))


if __name__ == '__main__': main()
