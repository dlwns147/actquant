"""E-0169 p4 analysis = analysis169.py (p3, unchanged, imported) with the contrast family reduced to the arms that exist (the carry pair B1 / B1c was dropped by the gate in p1).
Roles: G7, DB7, SHAM, RS, A1, A1c. Contrasts (5 per task): A1-A1c, A1-DB7, A1-SHAM, A1-RS, A1-G7. Simultaneous critical value = z(1 - 0.05/(2*5)) = 2.576 (Bonferroni, two-sided, 5 contrasts);
the fixed text's 2.84 belongs to the 11-contrast family and is NOT used; the bootstrap max-|t| value is printed beside it. decide() = the A1 branch of the fixed text only (mechanical flags; no B1).
usage: analysis169_p4.py rows.jsonl forecast.json out.json [ruler.jsonl] [meta.json]      --selftest"""
import sys, json
from statistics import NormalDist
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import analysis169 as A
ARMS = ['G7', 'DB7', 'SHAM', 'RS', 'A1', 'A1c']
CON = [('A1', 'A1c'), ('A1', 'DB7'), ('A1', 'SHAM'), ('A1', 'RS'), ('A1', 'G7')]
A.CON = CON; A.CRIT = round(NormalDist().inv_cdf(1 - 0.05 / (2 * len(CON))), 3)
def decide(o):
    m = o['math']['contrasts']; z = o['zebra']['contrasts']; r = o.get('ruler', {}).get('contrasts'); comps = ['A1c', 'DB7', 'SHAM', 'RS', 'G7']; f = {}; U = A.USEFUL
    f['math_gain_vs_SHAM_pp'] = m['A1-SHAM']['diff_pp']; f['gain_ge_4pp_vs_SHAM'] = m['A1-SHAM']['diff_pp'] >= U
    f['gain_vs_SHAM_exceeds_4pp_and_2SE'] = m['A1-SHAM']['diff_pp'] > max(U, 2 * m['A1-SHAM']['se_pp'])
    f['math_simul_lower_gt0_all'] = {c: m[f'A1-{c}']['simul_ci95'][0] > 0 for c in comps}; f['math_simul_lower_gt0_every'] = all(f['math_simul_lower_gt0_all'].values())
    f['zebra_resolved_loss'] = {c: z[f'A1-{c}']['simul_ci95'][1] < 0 for c in comps}; f['ruler_resolved_loss'] = {c: r[f'A1-{c}']['simul_ci95'][1] < 0 for c in comps} if r else None
    f['no_resolved_zebra_or_ruler_loss'] = (not any(f['zebra_resolved_loss'].values())) and (r is None or not any(f['ruler_resolved_loss'].values()))
    od = o['math']['ordering']; f['ordering_error_resolved_math'] = {k: v['error_resolved'] for k, v in od.items()}
    f['ordering_improved_vs_eq8'] = (od['a1']['error_resolved'] is not None and od['eq8']['error_resolved'] is not None and od['a1']['error_resolved'] < od['eq8']['error_resolved']) if 'a1' in od and 'eq8' in od else None
    up = m['A1-A1c']['simul_ci95'][1]; f['falsified_A1'] = bool(up < 1.0 and f['ordering_improved_vs_eq8'] is not True)
    f['control_wins'] = m['A1-A1c']['simul_ci95'][1] < 0; f['prior_plan_wins'] = {c: m[f'A1-{c}']['simul_ci95'][1] < 0 for c in ('DB7', 'SHAM', 'RS', 'G7')}
    f['math_ci_spans_useful_gain_vs_SHAM'] = m['A1-SHAM']['simul_ci95'][0] < U < m['A1-SHAM']['simul_ci95'][1]
    f['advance'] = bool(f['gain_ge_4pp_vs_SHAM'] and f['gain_vs_SHAM_exceeds_4pp_and_2SE'] and f['math_simul_lower_gt0_every'] and f['no_resolved_zebra_or_ruler_loss'] and f['ordering_improved_vs_eq8'] is True)
    return dict(A1=f)
A.decide = decide
if __name__ == '__main__':
    if sys.argv[1] == '--selftest':
        import numpy as np
        rng = np.random.default_rng(1); truth = dict(G7=.25, DB7=.45, SHAM=.46, RS=.47, A1=.52, A1c=.46); rows = []
        for t in ('math', 'zebra'):
            for i in range(600):
                z = rng.normal(0, .15)
                for p in ARMS:
                    for s in (1, 2): ok = int(rng.random() < min(max(truth[p] + z, 0), 1)); rows.append(dict(task=t, plan=p, item=f'{t}{i}', seed=s, correct=ok, capped=0))
        fc = dict(orders=dict(eq8={p: 1.0 for p in ARMS}, a1={p: -v for p, v in truth.items()}))
        r = A.analyse(rows, fc, None, None, arms=ARMS); c = r['math']['contrasts']['A1-SHAM']; print('CRIT', A.CRIT, 'contrasts', list(r['math']['contrasts'])); print('A1-SHAM (true +6):', round(c['diff_pp'], 2), round(c['se_pp'], 2))
        assert len(r['math']['contrasts']) == 5 and 3 < c['diff_pp'] < 9; print('decision keys', list(r['decision']['A1'])[:4]); print('SELFTEST OK'); sys.exit(0)
    rows = [json.loads(l) for l in open(sys.argv[1])]; fc = json.load(open(sys.argv[2])) if sys.argv[2] != '-' else None
    rl = [json.loads(l) for l in open(sys.argv[4])] if len(sys.argv) > 4 and sys.argv[4] != '-' else None; meta = json.load(open(sys.argv[5])) if len(sys.argv) > 5 else None
    json.dump(A.analyse(rows, fc, rl, meta, arms=ARMS), open(sys.argv[3], 'w'), indent=1)
