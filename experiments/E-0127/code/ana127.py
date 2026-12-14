"""E-0127 p1 smoke summary (facts only). usage: python ana127.py <rows_pm.jsonl> <scored.jsonl> <timing.jsonl> [ladder127.json]"""
import json, sys
import numpy as np
R = [json.loads(l) for l in open(sys.argv[1])]; S = {(r['id'], r['k']): r for r in map(json.loads, open(sys.argv[2]))}; T = json.loads(open(sys.argv[3]).readlines()[-1])
n = len(R); acc = float(np.mean([S[(r['id'], r['k'])]['value'] for r in R]))
ptr = np.array([r['ladder_ptr'] for r in R]); kv = np.array([r['n_kv_cuts'] for r in R]); st = np.array([r['n_state_cuts'] for r in R])
hit = np.array([r['cut_hit'] for r in R]); capr = np.array([r['hit_cap'] for r in R]); ex = np.array([r['exhausted'] for r in R]); ng = np.array([r['n_gen'] for r in R])
out = dict(n=n, acc=acc, acc_se=float(np.std([S[(r['id'], r['k'])]['value'] for r in R]) / np.sqrt(n)), cut_hit_rate=float(hit.mean()), n_cut_hit=int(hit.sum()), gen_cap_rate=float(capr.mean()),
           exhausted=int(ex.sum()), preempted_rows=int(sum(1 for r in R if r['preempted'])), n_gen_mean=float(ng.mean()), n_gen_sum=int(ng.sum()),
           ptr_quantiles={q: float(np.quantile(ptr[hit], q)) for q in (0, .25, .5, .75, 1)} if hit.any() else None,
           kv_cuts_quantiles={q: float(np.quantile(kv[hit], q)) for q in (0, .25, .5, .75, 1)} if hit.any() else None,
           state_cuts_quantiles={q: float(np.quantile(st[hit], q)) for q in (0, .25, .5, .75, 1)} if hit.any() else None,
           ptr_hist_bins_of_500={int(b): int(c) for b, c in zip(*np.unique(ptr[hit] // 500 * 500, return_counts=True))} if hit.any() else None,
           rows_with_any_kv_cut=int((kv > 0).sum()), ledger_peak_max=max(r['ledger_peak'] or 0 for r in R), tok_s=T['tok_s'], sec=T['sec'], gen_tokens=T['gen_tokens'], ctl=T['ctl'], v127=T['v127'], ladder_len=T['ladder_len'])
print(json.dumps(out, indent=1))
