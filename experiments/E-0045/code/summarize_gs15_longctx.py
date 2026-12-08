"""E-0045 rev 1-2 (exec_7): within-gs15 summary of the long-context grid + results/acceptance.json.
Per model x length x mode x style: peak prefill / decode memory, seconds, backend per phase, math calls, OOM / error, exact,
greedy ids vs fp (first divergence), JSD to fp (forced style: same fp ids, top-256 + tail bucket lower bound), packed vs fake
greedy agreement. The L40S FA2 reference rows (cross-GPU JSD / greedy tolerance) are pending on Slurm -> null there.
  python3 code/summarize_gs15_longctx.py   (from experiments/E-0045)"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
L_DIR = 'results/longctx'


def jsd_topk(ia, la, ib, lb):
    out = []
    for s in range(ia.shape[0]):
        ids = np.union1d(ia[s], ib[s]); pa = np.zeros(len(ids)); pb = np.zeros(len(ids))
        pa[np.searchsorted(ids, ia[s])] = np.exp(la[s]); pb[np.searchsorted(ids, ib[s])] = np.exp(lb[s])
        P = np.append(pa, max(0.0, 1 - pa.sum())); Q = np.append(pb, max(0.0, 1 - pb.sum())); M = 0.5 * (P + Q)
        kl = lambda X: float(np.sum(np.where(X > 0, X * (np.log(np.maximum(X, 1e-300)) - np.log(np.maximum(M, 1e-300))), 0)))  # noqa
        out.append(0.5 * (kl(P) + kl(Q)))
    return np.array(out)


def top(d, model, mode, style, L):
    p = os.path.join(d, f'top_{model}_{mode}_{style}_{L}.npz')
    return np.load(p) if os.path.exists(p) else None


table, lin, acc = [], [], {}
for model in ('llama', 'qwen3'):
    d = f'{L_DIR}/gs15_tf5_{model}'
    R = {(r['mode'], r['style'], r['L']): r for r in map(json.loads, open(f'{d}/rows.jsonl'))}
    for (mode, style, L), r in sorted(R.items(), key=lambda kv: (kv[0][2], kv[0][0], kv[0][1])):
        fp = R.get(('fp', 'full', L))
        g, gf = r.get('gen_ids') or [], (fp or {}).get('gen_ids') or []
        div = next((i for i, (a, b) in enumerate(zip(g, gf)) if a != b), None) if mode != 'fp' else None
        jsd = None
        if mode != 'fp' and style == 'forced':
            F, C = top(d, model, 'fp', 'full', L), top(d, model, mode, style, L)
            if F is not None and C is not None:
                j = jsd_topk(F['ids'], F['lp'], C['ids'], C['lp']); jsd = dict(mean=float(j.mean()), max=float(j.max()))
        pk_vs_fk = None
        if mode == 'packed' and ('fake', style, L) in R:
            gk = R[('fake', style, L)].get('gen_ids') or []
            dv = next((i for i, (a, b) in enumerate(zip(g, gk)) if a != b), None)
            pk_vs_fk = dict(identical=g == gk, first_divergence=dv)
        table.append(dict(model=model, L=L, mode=mode, style=style, error=r.get('error'), attn=r.get('attn_implementation'),
                          cache=r.get('cache_type'), base_GiB=r.get('base_GiB'), prefill_peak_GiB=r.get('prefill_peak_GiB'),
                          decode_peak_GiB=r.get('decode_peak_GiB'), prefill_s=r.get('prefill_s'), decode_s=r.get('decode_s'),
                          backend_prefill=r.get('backend_prefill'), backend_decode=r.get('backend_decode'),
                          math_calls=r.get('math_calls'), exact=r.get('exact'), n_gen=r.get('n_gen_until_eos'),
                          greedy_identical_to_fp=None if mode == 'fp' else (g == gf), first_div_vs_fp=div, jsd_to_fp_forced=jsd,
                          packed_vs_fake=pk_vs_fk, text=(r.get('text') or '')[:100]))
    for mode, style in sorted({k[:2] for k in R}):
        a, b = R.get((mode, style, 16384)), R.get((mode, style, 32768))
        if a and b and not a.get('error') and not b.get('error'):
            w = a['base_GiB']
            lin.append(dict(model=model, mode=mode, style=style, peak16=a['prefill_peak_GiB'], peak32=b['prefill_peak_GiB'],
                            total_ratio=b['prefill_peak_GiB'] / a['prefill_peak_GiB'],
                            above_weights_ratio=(b['prefill_peak_GiB'] - w) / (a['prefill_peak_GiB'] - w),
                            pass_total=b['prefill_peak_GiB'] <= 1.15 * 2 * a['prefill_peak_GiB'],
                            pass_above_weights=(b['prefill_peak_GiB'] - w) <= 1.15 * 2 * (a['prefill_peak_GiB'] - w)))
    rows = [t for t in table if t['model'] == model]
    acc[model] = dict(
        lengths=sorted({t['L'] for t in rows}), n_runs=len(rows), errors_or_oom=[(t['mode'], t['style'], t['L'], t['error']) for t in rows if t['error']],
        math_calls_total=sum(t['math_calls'] or 0 for t in rows),
        backends_prefill=sorted({k for t in rows for k in (t['backend_prefill'] or {})}),
        backends_decode=sorted({k for t in rows for k in (t['backend_decode'] or {})}),
        attn=sorted({t['attn'] for t in rows}))
acc['linear_memory_32k_le_1.15x2x16k'] = lin
acc['pass_linear_all'] = all(x['pass_total'] and x['pass_above_weights'] for x in lin)
acc['pass_no_oom_no_math'] = all(not acc[m]['errors_or_oom'] and acc[m]['math_calls_total'] == 0 for m in ('llama', 'qwen3'))
acc['jsd_greedy_vs_L40S_FA2'] = None
acc['jsd_greedy_vs_L40S_FA2_note'] = 'pending: L40S tf4 FA2 reference and L40S tf5 sdpa runs are queued on Slurm (maintenance); cross-GPU tolerance not evaluable yet'
acc['gpu'] = 'RTX PRO 6000 Blackwell (gs15), tf5 image actquant:tf5-gs15, sdpa'
json.dump(dict(acceptance=acc, table=table), open('results/acceptance.json', 'w'), indent=1, default=str)

# markdown
md = ['| model | L | mode | style | prefill GiB | decode GiB | prefill s | decode s | backend prefill | backend decode | math | exact | =fp greedy (1st div) | JSD→fp forced mean/max | packed=fake |',
      '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
f = lambda x, n=2: '-' if x is None else f'{x:.{n}f}'  # noqa
for t in table:
    j = t['jsd_to_fp_forced']; pf = t['packed_vs_fake']
    gfp = '-' if t['greedy_identical_to_fp'] is None else ('yes' if t['greedy_identical_to_fp'] else f"no ({t['first_div_vs_fp']})")
    md.append(f"| {t['model']} | {t['L']//1024}K | {t['mode']} | {t['style']} | {f(t['prefill_peak_GiB'])} | {f(t['decode_peak_GiB'])} | "
              f"{f(t['prefill_s'],1)} | {f(t['decode_s'],1)} | {','.join(f'{k}:{v}' for k, v in (t['backend_prefill'] or {}).items())} | "
              f"{','.join(f'{k}:{v}' for k, v in (t['backend_decode'] or {}).items())} | {t['math_calls']} | {t['exact']} | "
              f"{gfp} | "
              f"{'-' if not j else f(j['mean'],4)+'/'+f(j['max'],4)} | {'-' if not pf else ('yes' if pf['identical'] else 'no ('+str(pf['first_divergence'])+')')} |")
md += ['', '| model | mode | style | peak16 | peak32 | total ratio | above-weights ratio | pass (<=2.3) |', '|---|---|---|---|---|---|---|---|']
for x in lin:
    md.append(f"| {x['model']} | {x['mode']} | {x['style']} | {x['peak16']:.2f} | {x['peak32']:.2f} | {x['total_ratio']:.3f} | {x['above_weights_ratio']:.3f} | {x['pass_total'] and x['pass_above_weights']} |")
open('results/longctx/gs15_summary.md', 'w').write('\n'.join(md) + '\n')
print(json.dumps({k: v for k, v in acc.items() if k != 'linear_memory_32k_le_1.15x2x16k'}, default=str, indent=1))
