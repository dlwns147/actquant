"""E-0051 finalize: run51.py outputs (<raw>/<run_id>/<cfg>/rows.jsonl, sanity.json, j_*.npz; <raw>/<run_id>/info.json)
-> <out>/per_unit.jsonl, outputs.jsonl, metrics.json, acceptance.json, breakdown.md (+ finalize.done with the run ids).
  python3 finalize.py --raw results/full --out results [--expect_cfgs 20]
Acceptance (prereg, each model): (1) Kendall tau-b of the configurations' mean J between modes >= 0.9 (or identical
ranking) on gov and on wiki; (2) |J_packed - J_fake| / J_fake <= 2% per configuration and corpus; (3) per configuration
and task (json_kv 16K, niah 32K): paired exact-match difference packed - fake within [-1.5, +1.5] pp with its paired
bootstrap 95% interval including 0, and every configuration pair that fake separates (paired bootstrap 95% interval of
the fake difference excludes 0) ordered the same way by packed; (4) no error / NaN."""
import argparse, glob, json, os, random
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--raw', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--expect_cfgs', type=int, default=0); ap.add_argument('--boot', type=int, default=2000)
a = ap.parse_args()
METRIC = {'gov': 'jsd_gov', 'wiki': 'jsd_wt2', 'json': 'json_exact', 'niah': 'niah_exact'}
CTX = {'gov': 8192, 'wiki': 2048, 'json': 16384, 'niah': 32768}
MODES = ('fake', 'packed')

runs = sorted(d for d in glob.glob(os.path.join(a.raw, '*')) if os.path.exists(os.path.join(d, 'info.json')))
R, INFO, SAN, NPZ = [], {}, {}, {}
for d in runs:
    info = json.load(open(os.path.join(d, 'info.json')))
    m = info['model']
    for cfg, rec in info.get('C', {}).items():
        INFO[(m, cfg)] = dict(rec, run=os.path.basename(d), gpu=info.get('gpu'), host=info.get('host'), gs15_gpus=info.get('gs15_gpus'),
                              torch=info.get('torch'), transformers=info.get('transformers'), tf5_attn=info.get('tf5_attn'))
        cd = os.path.join(d, cfg)
        if os.path.exists(os.path.join(cd, 'rows.jsonl')):
            for ln in open(os.path.join(cd, 'rows.jsonl')):
                r = json.loads(ln); r['model'] = m; R.append(r)
        if os.path.exists(os.path.join(cd, 'sanity.json')):
            SAN[(m, cfg)] = json.load(open(os.path.join(cd, 'sanity.json')))
        for corpus in ('gov', 'wiki'):
            f = os.path.join(cd, f'j_{corpus}.npz')
            if os.path.exists(f):
                NPZ[(m, cfg, corpus)] = dict(np.load(f))

# de-duplicate (a re-run appends): keep the last row per (model, cfg, item, mode)
last = {}
for r in R:
    last[(r['model'], r['cfg'], r['item'], r['mode'])] = r
R = list(last.values())
os.makedirs(a.out, exist_ok=True)

# per_unit.jsonl ---------------------------------------------------------------------------------------------------------
with open(os.path.join(a.out, 'per_unit.jsonl'), 'w') as f:
    for r in sorted(R, key=lambda r: (r['model'], r['cfg'], r['item'], r['mode'])):
        kind = r['corpus'] if r['phase'] == 'j' else r['phase']
        f.write(json.dumps(dict(metric=METRIC[kind], group=r['mode'], unit=f"{r['model']}/{r['cfg']}/{r['item']}", value=r['value'],
                                by=dict(model=r['model'], configuration=f"{r['model']}/{r['cfg']}", metric=METRIC[kind],
                                        context_length=CTX[kind]))) + '\n')

# outputs.jsonl: generated text / signals per item and mode, first divergence step ----------------------------------------
pair = {}
for r in R:
    pair.setdefault((r['model'], r['cfg'], r['item']), {})[r['mode']] = r


def first_div(x, y):
    for i, (u, v) in enumerate(zip(x, y)):
        if u != v:
            return i
    return None if len(x) == len(y) else min(len(x), len(y))


div = {}
with open(os.path.join(a.out, 'outputs.jsonl'), 'w') as f:
    for (m, cfg, item), d in sorted(pair.items()):
        if len(d) < 2:
            continue
        fk, pk = d['fake'], d['packed']
        if fk['phase'] == 'j':
            z = NPZ.get((m, cfg, fk['corpus']))
            idx = int(item.split('_')[-1])
            if z is not None and idx < z['fake_top1'].shape[0]:
                t_f, t_p = z['fake_top1'][idx], z['packed_top1'][idx]
                dis = np.nonzero(t_f != t_p)[0]
                fd = int(dis[0]) if dis.size else None
                rec = dict(model=m, cfg=cfg, item=item, kind=fk['corpus'], first_divergence_step=fd, n_top1_disagree=int(dis.size),
                           n_tok=int(t_f.shape[0]), jsd=dict(fake=fk['value'], packed=pk['value']),
                           top1_agree_fp=dict(fake=fk['top1_agree_fp'], packed=pk['top1_agree_fp']),
                           margin_fake_at_div=(float(z['fake_margin'][idx][fd]) if fd is not None else None),
                           lp1_at_div=(dict(fake=float(z['fake_lp1'][idx][fd]), packed=float(z['packed_lp1'][idx][fd])) if fd is not None else None),
                           jsd_tok_maxabs_diff=float(np.abs(z['fake_jsd'][idx] - z['packed_jsd'][idx]).max()),
                           seconds_batch=dict(fake=fk['seconds_batch'], packed=pk['seconds_batch']),
                           peak_GiB=dict(fake=fk['peak_GiB'], packed=pk['peak_GiB']))
            else:
                rec = dict(model=m, cfg=cfg, item=item, kind=fk['corpus'], jsd=dict(fake=fk['value'], packed=pk['value']))
        else:
            fd = first_div(fk['gen_ids'], pk['gen_ids'])
            rec = dict(model=m, cfg=cfg, item=item, kind=fk['phase'], answer=fk['answer'], depth=fk['depth'], n_ctx=fk['n_ctx'],
                       first_divergence_step=fd,
                       fake=dict(text=fk['text'], pred=fk['pred'], exact=fk['value'], n_gen=fk['n_gen'], gen_ids=fk['gen_ids'],
                                 lp_chosen=fk['lp_chosen'], margin=fk['margin'], seconds=fk['seconds'], peak_GiB=fk['peak_GiB']),
                       packed=dict(text=pk['text'], pred=pk['pred'], exact=pk['value'], n_gen=pk['n_gen'], gen_ids=pk['gen_ids'],
                                   lp_chosen=pk['lp_chosen'], margin=pk['margin'], seconds=pk['seconds'], peak_GiB=pk['peak_GiB']),
                       top5_at_div=(dict(fake=fk['top5'][fd] if fd < len(fk['top5']) else None,
                                         packed=pk['top5'][fd] if fd < len(pk['top5']) else None) if fd is not None else None))
        div[(m, cfg, item)] = rec
        f.write(json.dumps(rec) + '\n')

# metrics.json ------------------------------------------------------------------------------------------------------------
rng = np.random.default_rng(0)


def boot_ci(diff, n=a.boot):
    diff = np.asarray(diff, float)
    if diff.size == 0:
        return [None, None]
    idx = rng.integers(0, diff.size, size=(n, diff.size))
    b = diff[idx].mean(1)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def tau_b(x, y):
    n = len(x); c = d = tx = ty = 0
    for i in range(n):
        for j in range(i + 1, n):
            s1 = np.sign(x[i] - x[j]); s2 = np.sign(y[i] - y[j])
            if s1 == 0 and s2 == 0:
                continue
            if s1 == 0:
                tx += 1
            elif s2 == 0:
                ty += 1
            elif s1 == s2:
                c += 1
            else:
                d += 1
    den = np.sqrt((c + d + tx) * (c + d + ty))
    return float((c - d) / den) if den > 0 else None


M = {}
for r in R:
    kind = r['corpus'] if r['phase'] == 'j' else r['phase']
    M.setdefault(r['model'], {}).setdefault(r['cfg'], {}).setdefault(kind, {}).setdefault(r['mode'], []).append(r)
metrics = {}
for m, cfgs in M.items():
    for cfg, kinds in cfgs.items():
        for kind, modes in kinds.items():
            e = {}
            for mode in MODES:
                rr = sorted(modes.get(mode, []), key=lambda r: r['item'])
                if not rr:
                    continue
                vals = [r['value'] for r in rr]
                e[mode] = dict(n=len(rr), mean=float(np.mean(vals)), nan=int(sum(r['nan'] for r in rr)),
                               seconds=float(sum(r.get('seconds', 0) for r in rr)) if kind in ('json', 'niah') else
                               float(sum(r['seconds_batch'] / r['batch'] for r in rr)),
                               peak_GiB=float(max(r['peak_GiB'] for r in rr)))
                if kind in ('json', 'niah'):
                    e[mode]['mean_n_gen'] = float(np.mean([r['n_gen'] for r in rr]))
            if 'fake' in e and 'packed' in e:
                f_ = {r['item']: r['value'] for r in modes['fake']}; p_ = {r['item']: r['value'] for r in modes['packed']}
                common = sorted(set(f_) & set(p_))
                dd = [p_[i] - f_[i] for i in common]
                e['n_paired'] = len(common)
                e['diff'] = float(np.mean(dd)) if dd else None
                if kind in ('gov', 'wiki'):
                    fm = float(np.mean([f_[i] for i in common]))
                    e['rel_diff'] = float(np.mean(dd) / fm) if fm else None
                else:
                    e['diff_pp'] = 100 * e['diff']; e['ci95_pp'] = [100 * x if x is not None else None for x in boot_ci(dd)]
                divs = [div[(m, cfg, i)].get('first_divergence_step') for i in common if (m, cfg, i) in div]
                e['n_diverged'] = int(sum(x is not None for x in divs))
                e['first_divergence_median'] = float(np.median([x for x in divs if x is not None])) if any(x is not None for x in divs) else None
            metrics.setdefault(m, {}).setdefault(cfg, {})[METRIC[kind]] = e
for (m, cfg), rec in INFO.items():
    metrics.setdefault(m, {}).setdefault(cfg, {})['_run'] = dict(run=rec['run'], errors=rec.get('errors', []), seconds=rec.get('seconds'),
                                                                 attn=rec.get('attn_implementation'), gpu=rec.get('gpu'),
                                                                 gs15_gpus=rec.get('gs15_gpus'), sanity=rec.get('sanity'))

# acceptance.json --------------------------------------------------------------------------------------------------------
acc = {}
for m, cfgs in M.items():
    A = dict(per_config={})
    names = sorted(cfgs)
    # (1) ranking by J
    for kind in ('gov', 'wiki'):
        fx = [metrics[m][c].get(METRIC[kind], {}).get('fake', {}).get('mean') for c in names]
        px = [metrics[m][c].get(METRIC[kind], {}).get('packed', {}).get('mean') for c in names]
        ok = [i for i in range(len(names)) if fx[i] is not None and px[i] is not None]
        fx2 = [fx[i] for i in ok]; px2 = [px[i] for i in ok]
        same = list(np.argsort(fx2)) == list(np.argsort(px2))
        t = tau_b(fx2, px2) if len(ok) > 1 else None
        A[f'c1_rank_{kind}'] = dict(n_cfg=len(ok), identical=bool(same), tau_b=t,
                                    order_fake=[names[ok[i]] for i in np.argsort(fx2)], order_packed=[names[ok[i]] for i in np.argsort(px2)],
                                    pass_=bool(same or (t is not None and t >= 0.9)))
    # (2) relative J difference
    worst = []
    for c in names:
        for kind in ('gov', 'wiki'):
            e = metrics[m][c].get(METRIC[kind], {})
            if e.get('rel_diff') is not None:
                A['per_config'].setdefault(c, {})[f'c2_rel_{kind}'] = e['rel_diff']
                worst.append((abs(e['rel_diff']), c, kind, e['rel_diff']))
    A['c2_rel_J'] = dict(max_abs=max(worst)[0] if worst else None, worst=[w[1:] for w in sorted(worst, reverse=True)[:5]],
                         fails=[w[1:] for w in worst if w[0] > 0.02], pass_=bool(worst) and all(w[0] <= 0.02 for w in worst))
    # (3) exact match
    for kind in ('json', 'niah'):
        fails, rows = [], {}
        for c in names:
            e = metrics[m][c].get(METRIC[kind])
            if not e or 'diff_pp' not in e:
                continue
            lo, hi = e['ci95_pp']
            ok = abs(e['diff_pp']) <= 1.5 and lo <= 0 <= hi
            rows[c] = dict(fake=e['fake']['mean'], packed=e['packed']['mean'], diff_pp=e['diff_pp'], ci95_pp=e['ci95_pp'], pass_=ok)
            A['per_config'].setdefault(c, {})[f'c3_{kind}'] = rows[c]
            if not ok:
                fails.append(c)
        # pairwise ranking where fake separates
        sep, flips = [], []
        items = {}
        for c in names:
            mm = M[m][c].get(kind, {})
            if 'fake' in mm and 'packed' in mm:
                items[c] = ({r['item']: r['value'] for r in mm['fake']}, {r['item']: r['value'] for r in mm['packed']})
        cs = sorted(items)
        for i in range(len(cs)):
            for j in range(i + 1, len(cs)):
                fi, pi = items[cs[i]]; fj, pj = items[cs[j]]
                com = sorted(set(fi) & set(fj) & set(pi) & set(pj))
                if not com:
                    continue
                dfk = [fi[k] - fj[k] for k in com]
                lo, hi = boot_ci(dfk)
                if lo is not None and (lo > 0 or hi < 0):
                    dpk = float(np.mean([pi[k] - pj[k] for k in com]))
                    s = (cs[i], cs[j], float(np.mean(dfk)), dpk)
                    sep.append(s)
                    if np.sign(dpk) != np.sign(np.mean(dfk)):
                        flips.append(s)
        A[f'c3_{kind}'] = dict(n_cfg=len(rows), fails=fails, separated_pairs=len(sep), flipped_pairs=flips,
                               pass_=bool(rows) and not fails and not flips)
    # (4) errors / NaN
    errs = [(c, e) for (mm, c), rec in INFO.items() if mm == m for e in rec.get('errors', [])]
    nans = [(c, k, md) for c in names for k, e in metrics[m][c].items() if not k.startswith('_') for md in MODES
            if isinstance(e, dict) and e.get(md, {}).get('nan')]
    A['c4_no_error_nan'] = dict(errors=[(c, e.get('phase'), e.get('error')) for c, e in errs], nan=nans, pass_=not errs and not nans)
    A['n_cfg'] = len(names)
    if a.expect_cfgs:
        A['complete'] = len(names) == a.expect_cfgs
    acc[m] = A
json.dump(metrics, open(os.path.join(a.out, 'metrics.json'), 'w'), indent=1)
json.dump(acc, open(os.path.join(a.out, 'acceptance.json'), 'w'), indent=1)

# breakdown.md -----------------------------------------------------------------------------------------------------------
L = ['# E-0051 breakdown (model x configuration x metric; context length in the metric name)', '',
     '| model | configuration | metric (ctx) | n | fake | packed | packed - fake | rel / 95% CI (pp) | diverged items | s fake / packed | peak GiB f / p |',
     '|---|---|---|---|---|---|---|---|---|---|---|']
for m in sorted(metrics):
    for c in sorted(metrics[m]):
        for k, e in sorted(metrics[m][c].items()):
            if k.startswith('_') or 'fake' not in e or 'packed' not in e:
                continue
            kind = [x for x, y in METRIC.items() if y == k][0]
            rel = f"{100 * e['rel_diff']:+.2f}%" if e.get('rel_diff') is not None else (f"[{e['ci95_pp'][0]:+.1f}, {e['ci95_pp'][1]:+.1f}]" if e.get('ci95_pp') else '')
            L.append(f"| {m} | {c} | {k} ({CTX[kind]}) | {e['n_paired']} | {e['fake']['mean']:.5f} | {e['packed']['mean']:.5f} | {e['diff']:+.5f} | {rel} | "
                     f"{e['n_diverged']} | {e['fake']['seconds']:.0f} / {e['packed']['seconds']:.0f} | {e['fake']['peak_GiB']:.1f} / {e['packed']['peak_GiB']:.1f} |")
open(os.path.join(a.out, 'breakdown.md'), 'w').write('\n'.join(L) + '\n')
done = dict(runs=[os.path.basename(d) for d in runs], n_rows=len(R), models={m: sorted(c) for m, c in M.items()})
if not a.expect_cfgs or all(len(M.get(m, {})) for m in M) and sum(len(c) for c in M.values()) == a.expect_cfgs:
    json.dump(done, open(os.path.join(a.out, 'finalize.done'), 'w'), indent=1)
print(json.dumps({m: {k: v.get('pass_') for k, v in A.items() if isinstance(v, dict) and 'pass_' in v} for m, A in acc.items()}))
