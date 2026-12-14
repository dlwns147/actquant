"""E-0124 p1 analysis (runs on gs15 inside aqrl_main; numpy only, cwd /SSD/actquant_rloop/E-0124).
  python ana124.py table  -> results/jsd_table.json + results/jsd_table.md  (per cell: whole, last512, pos8-16K ... as ana118p6 item_scores: mean over positions per item, then over items)
  python ana124.py picks  -> results/queue_acc.json: per cap the joint plan with the smallest last512 JSD and the runner-up (distinct joint plans only; rule fixed before any JSD cell was read),
                             x seeds 0, 1, 2 (one seed per job)."""
import json, sys, glob, os
import numpy as np
T = np.load('p6/teacher_p6.npz'); tnll = -T['tok_lp'].astype(np.float64)
J = json.load(open('plans_j/joint124.json'))['plans']
POS = [(0, 2048), (2048, 4096), (4096, 8192), (8192, 16384)]; PN = ['pos0-2K', 'pos2-4K', 'pos4-8K', 'pos8-16K']
def cell(name):
    d = json.load(open(f'cells/{name}.json')); z = np.load(f'cells/{name}.npz'); ids, lens, base = d['ids'], d['lens'], d['base']; j, nl, t1 = z['jsd'], z['nll'], z['top1']
    R = {k: [] for k in ['whole', 'last512', 'pre512'] + PN + ['nll_whole', 'top1_whole']}
    for n in range(len(ids)):
        s = slice(base[n], base[n] + lens[n]); x = j[s]; L = lens[n]
        R['whole'].append(x.mean()); R['last512'].append(x[-512:].mean()); R['pre512'].append(x[:512].mean()); R['nll_whole'].append((nl[s] - tnll[s]).mean()); R['top1_whole'].append(1 - t1[s].mean())
        for (lo, hi), pn in zip(POS, PN): R[pn].append(x[lo:hi].mean() if L > lo else np.nan)
    i = d['info']
    out = {k: float(np.nanmean(v)) for k, v in R.items()}; out['n_items_pos8-16K'] = int(np.sum(~np.isnan(R['pos8-16K'])))
    out.update(proc_sec=i.get('proc_sec'), sec=i.get('sec'), preempted=i.get('preempted'), n_token_mismatch=i.get('n_token_mismatch'), count_not_one=i.get('count_not_one'),
               over_rows=(i.get('v121') or {}).get('over_rows'), s32_recycles=(i.get('s32') or {}).get('recycles'), s32_rows_hwm=(i.get('s32') or {}).get('rows_hwm'), jsd_tok_mean=i.get('jsd_mean'), per_item_last512=[float(v) for v in R['last512']], per_item_whole=[float(v) for v in R['whole']])
    return out
def table():
    rows = {}
    for f in sorted(glob.glob('cells/*.json')):
        n = os.path.basename(f)[:-5]
        if os.path.exists(f'cells/{n}.npz'): rows[n] = cell(n)
    json.dump(rows, open('results/jsd_table.json', 'w'))
    L = ['| cell | M | kind | last512 x1e3 | pos8-16K x1e3 | whole x1e3 | dNLL whole | 1-top1 | proc s | preempted | mismatch | not-one | over_rows | s32 recycles |', '|' + '---|' * 14]
    for n, r in sorted(rows.items(), key=lambda kv: (int(kv[0].split('_m')[-1]) if '_m' in kv[0] else int(kv[0].split('M')[1].split('L')[0]) if kv[0].startswith('M') else 0, kv[1]['last512'])):
        M = n.split('_m')[-1] if '_m' in n else n.split('M')[1].split('L')[0] if n.startswith('M') else '-'; kind = 'joint' if n.startswith('M') else 'corner' if '_m' in n else 'A0'
        L.append(f"| {n} | {M} | {kind} | {r['last512'] * 1e3:.4f} | {r['pos8-16K'] * 1e3:.4f} | {r['whole'] * 1e3:.4f} | {r['nll_whole']:.5f} | {r['top1_whole']:.4f} | {r['proc_sec']:.0f} | {r['preempted']} | {r['n_token_mismatch']} | {r['count_not_one']} | {r['over_rows']} | {r['s32_recycles']} |")
    open('results/jsd_table.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
    return rows
def picks():
    rows = json.load(open('results/jsd_table.json')) if os.path.exists('results/jsd_table.json') else table()
    q = []; sel = {}
    for M in (96, 128, 160):
        cand = [(rows[k]['last512'], k) for k, r in J.items() if r.get('M') == M and not r.get('sig_dup_of') and k in rows and not rows[k]['preempted'] and not rows[k]['n_token_mismatch'] and not rows[k]['count_not_one']]
        cand.sort(); sel[M] = [k for _, k in cand[:2]]
        for rank, k in enumerate(sel[M]):
            r = J[k]
            args = f"--kv MIX --kvplan plans_j/{r['kv_plan']} --mb {M} " + ('--state fp32' if r['state_kind'] == 'fp32' else f"--state J{k.replace('_', '')} --s32 plans_j/{r['state_plan']} --state-bytes {r['state_plan_bytes']}")
            for kk in (0, 1, 2): q.append(dict(id=f'a-{k}-k{kk}', est_h=0.5, kind='acc', pick=['argmin', 'runner-up'][rank], cap=M, cmd=f'bash code/acc124.sh {k} {kk} {args}'))
    json.dump(q, open('results/queue_acc.json', 'w'), indent=1); json.dump(sel, open('results/picks.json', 'w')); print('picks', sel)
if __name__ == '__main__': {'table': table, 'picks': picks}[sys.argv[1]]()
