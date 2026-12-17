"""E-0139 p1 analysis: Spearman(replay price, one-step price) over 768 heads per width, per layer band, top-20% overlap, stuck-cell fractions, trace-bootstrap CI.
usage: python3 ana139.py prices.npz [out.json]   (numpy only)"""
import sys, json, numpy as np
d = np.load(sys.argv[1], allow_pickle=True); nt = d['ntok']; ntr = len(nt)
def rank(x):
    o = np.argsort(x, kind='stable'); r = np.empty(len(x)); r[o] = np.arange(len(x))
    for v in np.unique(x):             # average ties
        m = x == v
        if m.sum() > 1: r[m] = r[m].mean()
    return r
def sp(a, b): return float(np.corrcoef(rank(a), rank(b))[0, 1])
def price(k, b, idx=None):                       # [24*32] mean over traces of sum/T (per-trace token-normalised)
    P = d[f'{k}_{b}']; idx = range(P.shape[0]) if idx is None else idx
    return np.mean([P[i].reshape(-1) / max(nt[i], 1) for i in idx], 0)
BANDS = [(0, 6), (6, 12), (12, 18), (18, 24)]
def topset(x, lo, hi):
    y = x.reshape(24, 32)[lo:hi].reshape(-1); k = int(np.ceil(0.2 * len(y))); return set(np.argsort(-y)[:k].tolist()), len(y)
R = {'ntok': nt.tolist(), 'chk': json.loads(str(d['chk']))}
rng = np.random.default_rng(0)
for b in [int(x) for x in d['widths'] if int(x) != 32]:
    r, o = price('rep', b), price('one', b); res = {}
    res['spearman_all'] = sp(r, o); res['pearson_log'] = float(np.corrcoef(np.log(r + 1e-30), np.log(o + 1e-30))[0, 1])
    bs = [sp(price('rep', b, ix), price('one', b, ix)) for ix in (rng.integers(0, len(nt), len(nt)) for _ in range(200))]
    res['spearman_boot_trace_2.5_97.5'] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    res['bands'] = {}
    for lo, hi in BANDS:
        A, n = topset(r, lo, hi); B, _ = topset(o, lo, hi)
        res['bands'][f'{lo}-{hi-1}'] = dict(spearman=sp(r.reshape(24, 32)[lo:hi].reshape(-1), o.reshape(24, 32)[lo:hi].reshape(-1)), n_top=len(A), overlap=len(A & B) / len(A), changed=1 - len(A & B) / len(A),
                                            median_rep=float(np.median(r.reshape(24, 32)[lo:hi])), median_one=float(np.median(o.reshape(24, 32)[lo:hi])), ratio_med=float(np.median(r.reshape(24, 32)[lo:hi] / np.maximum(o.reshape(24, 32)[lo:hi], 1e-30))))
    res['ratio_rep_over_one_median'] = float(np.median(r / np.maximum(o, 1e-30)))
    # global top-20% over all heads
    k = int(np.ceil(0.2 * 768)); A = set(np.argsort(-r)[:k].tolist()); B = set(np.argsort(-o)[:k].tolist()); res['global_top20_overlap'] = len(A & B) / k
    st, el = d[f'stuck_{b}'].sum(0).reshape(-1), d[f'elig_{b}'].sum(0).reshape(-1)
    fr = st / np.maximum(el, 1); res['stuck_frac_median'] = float(np.median(fr)); res['stuck_frac_by_band_median'] = {f'{lo}-{hi-1}': float(np.median(fr.reshape(24, 32)[lo:hi])) for lo, hi in BANDS}
    res['stuck_frac_vs_ratio_spearman'] = sp(fr, r / np.maximum(o, 1e-30))
    res['per_trace_spearman'] = [sp(d[f'rep_{b}'][i].reshape(-1), d[f'one_{b}'][i].reshape(-1)) for i in range(len(nt))]
    stop = res['spearman_all'] >= 0.95 and all(v['changed'] <= 0.20 for v in res['bands'].values()); res['stop_rule_met_this_width'] = bool(stop)
    R[f'w{b}'] = res
R['stop_rule_met_all_widths'] = bool(all(R[k]['stop_rule_met_this_width'] for k in R if k.startswith('w')))
json.dump(R, open(sys.argv[2] if len(sys.argv) > 2 else '/dev/stdout', 'w'), indent=1) if len(sys.argv) > 2 else print(json.dumps(R, indent=1))
