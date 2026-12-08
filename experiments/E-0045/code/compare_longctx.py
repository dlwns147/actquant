"""E-0045 rev 1-2: summarise longctx_validate.py runs and compute the Blackwell acceptance rows.
  python3 compare_longctx.py <out.json> <tag>=<run dir> [<tag>=<run dir> ...] [--ref <tag>] [--cmp <tag>]
Per run dir: rows.jsonl (+ top_*.npz). Output: per (tag, model, mode, style, L) peak memory (prefill / decode), seconds,
backend per phase, math calls, error, exact, n_gen; and for --cmp vs --ref (default: the first two tags):
  - greedy outputs identical (all 64 ids), first divergence step;
  - JSD(ref || cmp) per step over the steps before the first divergence (identically conditioned), from the top-k log-probs
    (union of both top-k sets + one tail bucket: a lower bound of the full JSD; exact when the tail mass is ~0);
  - JSD to FP16 of each compressed run (style forced: decoding the same tag's fp greedy ids, vs mode fp, 64 steps) and the
    prereg's relative difference |JSD_cmp - JSD_ref| / JSD_ref (<= 2 %);
  - linear memory: peak(32K) <= 1.15 x 2 x peak(16K) per tag / model / mode / style, on the peak above the weights
    (prefill_peak - weights) and on the total peak; no OOM and no math call at any length."""
import json, os, sys
import numpy as np

args = [x for x in sys.argv[2:] if not x.startswith('--')]
opt = dict(zip([x[2:] for x in sys.argv if x.startswith('--')], [sys.argv[i + 1] for i, x in enumerate(sys.argv) if x.startswith('--')]))
args = [x for x in args if x not in opt.values()]
runs = dict(x.split('=', 1) for x in args)
tags = list(runs)
ref, cmp_ = opt.get('ref', tags[0]), opt.get('cmp', tags[1] if len(tags) > 1 else None)
R = {}
for t, d in runs.items():
    for r in map(json.loads, open(os.path.join(d, 'rows.jsonl'))):
        R[(t, r['model'], r['mode'], r['style'], r['L'])] = (r, d)


def top(t, model, mode, style, L):
    d = runs[t]
    p = os.path.join(d, f'top_{model}_{mode}_{style}_{L}.npz')
    return np.load(p) if os.path.exists(p) else None


def jsd_topk(ia, la, ib, lb):
    """per-step JSD from top-k (ids, log-probs) of two distributions; tail mass in one bucket."""
    out = []
    for s in range(ia.shape[0]):
        ids = np.union1d(ia[s], ib[s])
        pa = np.zeros(len(ids)); pb = np.zeros(len(ids))
        pa[np.searchsorted(ids, ia[s])] = np.exp(la[s]); pb[np.searchsorted(ids, ib[s])] = np.exp(lb[s])
        # ids present in one top-k but not the other: unknown in the other -> assigned to its tail bucket
        ta, tb = max(0.0, 1 - pa.sum()), max(0.0, 1 - pb.sum())
        P = np.append(pa, ta); Q = np.append(pb, tb); M = 0.5 * (P + Q)
        kl = lambda X: float(np.sum(np.where(X > 0, X * (np.log(np.maximum(X, 1e-300)) - np.log(np.maximum(M, 1e-300))), 0)))  # noqa: E731
        out.append(0.5 * (kl(P) + kl(Q)))
    return np.array(out)


rows = []
for (t, model, mode, style, L), (r, d) in sorted(R.items()):
    row = dict(tag=t, model=model, mode=mode, style=style, L=L, error=r.get('error'), gpu=r.get('gpu'), stack=r.get('stack'),
               attn=r.get('attn_implementation'), prefill_peak_GiB=r.get('prefill_peak_GiB'), decode_peak_GiB=r.get('decode_peak_GiB'),
               base_GiB=r.get('base_GiB'), prefill_s=r.get('prefill_s'), decode_s=r.get('decode_s'), math_calls=r.get('math_calls'),
               backend_prefill=r.get('backend_prefill'), backend_decode=r.get('backend_decode'), exact=r.get('exact'),
               n_gen_until_eos=r.get('n_gen_until_eos'), text=(r.get('text') or '')[:120])
    rows.append(row)
out = dict(rows=rows, ref=ref, cmp=cmp_, pairs=[], jsd_to_fp=[], linear=[])

# stack / GPU comparison
if cmp_:
    for (t, model, mode, style, L), (r, d) in sorted(R.items()):
        if t != ref or (cmp_, model, mode, style, L) not in R:
            continue
        rc = R[(cmp_, model, mode, style, L)][0]
        if r.get('error') or rc.get('error'):
            out['pairs'].append(dict(model=model, mode=mode, style=style, L=L, error_ref=r.get('error'), error_cmp=rc.get('error')))
            continue
        ga, gb = r['gen_ids'], rc['gen_ids']
        if style == 'forced':  # forced on each stack's own fp ids: comparable while the two fp runs agree
            ga, gb = R[(ref, model, 'fp', 'full', L)][0].get('gen_ids') or [], R[(cmp_, model, 'fp', 'full', L)][0].get('gen_ids') or []
        div = next((i for i, (x, y) in enumerate(zip(ga, gb)) if x != y), None)
        A, B = top(ref, model, mode, style, L), top(cmp_, model, mode, style, L)
        n = len(ga) if div is None else div + 1  # steps conditioned on identical prefixes (incl. the divergent step)
        j = jsd_topk(A['ids'][:n], A['lp'][:n], B['ids'][:n], B['lp'][:n]) if A is not None and B is not None else None
        out['pairs'].append(dict(model=model, mode=mode, style=style, L=L, gen_identical=ga == gb, first_divergence=div,
                                 exact_ref=r['exact'], exact_cmp=rc['exact'], jsd_steps=n,
                                 jsd_mean=None if j is None else float(j.mean()), jsd_max=None if j is None else float(j.max()),
                                 dlp_step0=abs(r['lp_chosen'][0] - rc['lp_chosen'][0]),
                                 top1_agree_steps=None if A is None else float(np.mean(A['ids'][:n, 0] == B['ids'][:n, 0]))))
    # JSD to FP16 per stack (prereg compressed tolerance): style 'forced' = the compressed model decoding the same stack's fp
    # greedy ids, so all steps are conditioned identically to the fp run; mean over the 64 steps
    for (t, model, mode, style, L), (r, d) in sorted(R.items()):
        if t != ref or mode == 'fp' or style != 'forced' or (cmp_, model, mode, style, L) not in R:
            continue
        v = {}
        for tag in (ref, cmp_):
            F, C = top(tag, model, 'fp', 'full', L), top(tag, model, mode, style, L)
            v[tag] = None if F is None or C is None else float(jsd_topk(F['ids'], F['lp'], C['ids'], C['lp']).mean())
        rel = None if not v.get(ref) or v.get(cmp_) is None else abs(v[cmp_] - v[ref]) / v[ref]
        out['jsd_to_fp'].append(dict(model=model, mode=mode, style=style, L=L, jsd_ref=v.get(ref), jsd_cmp=v.get(cmp_), rel_diff=rel,
                                     within_2pct=None if rel is None else rel <= 0.02))

# linear memory per tag
for t in tags:
    for model in sorted({k[1] for k in R if k[0] == t}):
        for mode in sorted({k[2] for k in R if k[0] == t and k[1] == model}):
            for style in sorted({k[3] for k in R if k[0] == t and k[1] == model and k[2] == mode}):
                a16, a32 = R.get((t, model, mode, style, 16384), (None,))[0], R.get((t, model, mode, style, 32768), (None,))[0]
                Ls = sorted(k[4] for k in R if k[:4] == (t, model, mode, style))
                errs = {L: R[(t, model, mode, style, L)][0].get('error') for L in Ls}
                maths = {L: R[(t, model, mode, style, L)][0].get('math_calls') for L in Ls}
                row = dict(tag=t, model=model, mode=mode, style=style, lengths=Ls, errors={L: e for L, e in errs.items() if e},
                           math_calls=maths, peaks_GiB={L: R[(t, model, mode, style, L)][0].get('prefill_peak_GiB') for L in Ls})
                if a16 and a32 and not a16.get('error') and not a32.get('error'):
                    w = a16['base_GiB']
                    row.update(total_ratio=a32['prefill_peak_GiB'] / a16['prefill_peak_GiB'],
                               above_weights_ratio=(a32['prefill_peak_GiB'] - w) / max(1e-9, a16['prefill_peak_GiB'] - w))
                    row['linear_pass'] = row['above_weights_ratio'] <= 2 * 1.15
                out['linear'].append(row)
json.dump(out, open(sys.argv[1], 'w'), indent=1, default=str)
for k in ('pairs', 'jsd_to_fp', 'linear'):
    print(f'== {k}')
    for x in out[k]:
        print(json.dumps(x, default=str)[:400])
