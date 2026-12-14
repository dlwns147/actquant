"""E-0118 p7 fact (2): long-input feasibility at 64K / 128K on the sched118 / bytes116 ledger (no GPU). = feas118p4 (prompt protection OFF,
one total budget N = Bb(0), one-shot prefill then classic SnapKV at the first decode step, evicted = sum of (c - N), ledger = streaming steady
state) with ONE change: sched118.Sched.Bb's binary search stops at 65,536 tokens (written for <= 32K prompts); from 768 MB up the true N is
larger, so Sched7.Bb searches up to 2^20 (and info()'s tokens_at_2b up to 2^20). Thresholds T and the ledger are sched118's, unchanged.
  python feas118p7.py reservation.json items_dir out.json [M64 list] [M128 list] [tasks]"""
import json, sys
import sched118 as SC
from feas118p4 import traj

ARMS = ['PK', 'SPK', 'S20', 'S30', 'ALL16']
MS = {'64k': [256, 320, 352, 384, 448, 512, 768], '128k': [512, 640, 704, 768, 896, 1024, 1536]}
TASKS = ['ru_mk3', 'ru_vt', 'ru_cwe', 'ru_qa2']


class Sched7(SC.Sched):
    def Bb(s, P):
        lo, hi = 0, 1 << 20
        while lo < hi:
            m = (lo + hi + 1) // 2
            if s.evict_total(P, m) <= s.M: lo = m
            else: hi = m - 1
        assert lo < (1 << 20)
        return lo

    def info(s):
        d = super().info(); lo, hi = 0, 1 << 20
        while lo < hi:
            m = (lo + hi + 1) // 2
            if s.L.kv(2, m * 128) <= s.B: lo = m
            else: hi = m - 1
        d['tokens_at_2b'] = lo * 128; return d


def main(res, items, out, ms=None, tasks=None):
    model = json.load(open(res))['model']; tasks = tasks or TASKS; ms = ms or MS
    J = dict(doc=__doc__.split('  python')[0], tasks=tasks, cells=[])
    for L, Ms in ms.items():
        its = []
        for t in tasks:
            for x in json.load(open(f'{items}/{t}@{L}.json')): its.append((t, int(x['n_in']), int(x['cap'])))
        Ps = [p for _, p, _ in its]
        for M in Ms:
            for arm in ARMS:
                S = Sched7(model, arm, M * 1e6); N = S.Bb(0)
                tr = [traj(S, N, p, cap) for _, p, cap in its]
                evs = [r['evicted'] for r in tr]
                per_task = {}
                for (t, p, cap), r in zip(its, tr):
                    d = per_task.setdefault(t, dict(n=0, n_evict=0, ev_sum=0, ev_max=0, frac_max=0.0))
                    d['n'] += 1; d['n_evict'] += r['evicted'] > 0; d['ev_sum'] += r['evicted']; d['ev_max'] = max(d['ev_max'], r['evicted'])
                    d['frac_max'] = max(d['frac_max'], r['evicted'] / p)
                J['cells'].append(dict(M=M, arm=arm, L=L, fixed=S.fixed, kv_budget=S.B, T=S.T, N=N, tokens_at_2b=S.info()['tokens_at_2b'],
                                       P_range=[min(Ps), max(Ps)], width_prompt_end=sorted({S.width(p) for p in Ps}),
                                       width_last=sorted({S.width(p + cap) for _, p, cap in its}),
                                       prot_infeasible=sum(S.Bb(p) < 128 for p in Ps), unprot_infeasible=N < 256,
                                       rows_evicting=sum(e > 0 for e in evs), n=len(its), evicted_mean=sum(evs) / len(evs),
                                       evicted_mean_evicting=(sum(evs) / max(1, sum(e > 0 for e in evs))), evicted_max=max(evs),
                                       evicted_frac_max=max(r['evicted'] / p for r, p in zip(tr, Ps)),
                                       kv_bits_eff=round(16 * S.L.kv(S.width(max(Ps)), max(Ps)) / S.L.kv(16, max(Ps)), 2),   # incl. scales, vs bf16
                                       peak_max=max(r['peak'] for r in tr), over_M=sum(r['peak'] > S.M for r in tr), per_task=per_task))
    json.dump(J, open(out, 'w'), indent=1)
    print('| len | M (MB) | arm | T (16>8/8>4/4>2) | N | width @P | width @end | protected rule infeasible rows | rows evicting | evicted prompt tokens mean (evicting rows) / max (max %) | ledger peak max | over M |')
    print('|---|---|---|---|---|---|---|---|---|---|---|---|')
    for c in J['cells']:
        print(f"| {c['L']} | {c['M']} | {c['arm']} | {' / '.join(f'{t:,}' for t in c['T'])} | {c['N']:,}{' INFEASIBLE' if c['unprot_infeasible'] else ''} | "
              f"{','.join(map(str, c['width_prompt_end']))} | {','.join(map(str, c['width_last']))} | {c['prot_infeasible']} | "
              f"{c['rows_evicting']}/{c['n']} | {c['evicted_mean_evicting']:,.0f} / {c['evicted_max']:,} ({100 * c['evicted_frac_max']:.0f}%) | {c['peak_max']:,} | {c['over_M']} |")


if __name__ == '__main__':
    a = sys.argv[1:]
    ms = None
    if len(a) > 4: ms = {'64k': [int(v) for v in a[3].split(',')], '128k': [int(v) for v in a[4].split(',')]}
    main(a[0], a[1], a[2], ms, a[5].split(',') if len(a) > 5 else None)
