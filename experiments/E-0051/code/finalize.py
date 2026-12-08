"""E-0051 finalize: run51.py outputs (<raw>/<run_id>/<cfg>/rows.jsonl, sanity.json, j_*.npz; <raw>/<run_id>/info.json)
-> <out>/per_unit.jsonl, outputs.jsonl, metrics.json, acceptance.json, breakdown.md (+ finalize.done with the run ids).
  python3 finalize.py --raw results/full --out results --cfgs_json <inputs>/cfgs.json [--expect qwen3=all;llama=all]
         [--n_items gov=16,wiki=32,json=200,niah=100]
Completeness (exec_6, launch_1 issue 5): the expected configuration ids per model (--expect, names from cfgs.json) and the
expected item ids per task (gov_00.., wiki_00.., json_000.., niah_000..) must each have a row in BOTH modes. Rows of
unexpected configurations / items are listed and excluded. A model's acceptance rows pass only when the model is complete
(pass_computed keeps the value on the rows present); finalize.done is written only when every expected model is complete.
J value = the mean over all 512 positions (run51.py, exec_7); value_all512 rows appear only for older raw outputs.
Ranking identity (c1) compares tie-aware ranks (scipy rankdata 'min'), else Kendall tau-b >= 0.9.
score.py path (exec_6, launch_1 issue 4): per_unit.jsonl also gets metric 'acceptance', group <model>, one unit per
criterion (and per configuration x corpus / task for c2 / c3), value 1 = pass / 0 = fail, so a predictions row
{metric: acceptance, group: <model>, direction: above, threshold: 0.999} is met iff every criterion of that model passes.
Acceptance (prereg, each model): (1) Kendall tau-b of the configurations' mean J between modes >= 0.9 (or identical
ranking) on gov and on wiki; (2) |J_packed - J_fake| / J_fake <= 2% per configuration and corpus; (3) per configuration
and task (json_kv 16K, niah 32K): paired exact-match difference packed - fake within [-1.5, +1.5] pp with its paired
bootstrap 95% interval including 0, and every configuration pair that fake separates (paired bootstrap 95% interval of
the fake difference excludes 0) ordered the same way by packed; (4) no error / NaN.
exec_8 (launch_2 issues 1-3): (1) a nonfinite configuration mean J makes that model x corpus ranking unevaluable (c1
fails, the configuration and mode are named) and enters c4; acceptance.json is always written. (2) c2 requires a finite
ratio within 2% for EVERY expected configuration x corpus; an undefined ratio (fake mean 0, nonfinite, missing) is listed
in the c2 fails. (4) c4 also reads every nonfinite number in sanity.json / info.json sanity (run51.py records them in
'nonfinite' since exec_8; older files are scanned value by value) and every nonfinite row value."""
import argparse, glob, json, math, os, random
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--raw', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--cfgs_json', required=True); ap.add_argument('--expect', default='qwen3=all;llama=all')
ap.add_argument('--n_items', default='gov=16,wiki=32,json=200,niah=100'); ap.add_argument('--boot', type=int, default=2000)
a = ap.parse_args()
from scipy.stats import rankdata  # noqa: E402
CF = json.load(open(a.cfgs_json))
EXPECT = {}
for part in a.expect.split(';'):
    m_, v_ = part.split('=')
    EXPECT[m_] = [c['name'] for c in CF[m_]] if v_ == 'all' else v_.split(',')
    assert set(EXPECT[m_]) <= {c['name'] for c in CF[m_]}, (m_, EXPECT[m_])
NI = {k: int(v) for k, v in (x.split('=') for x in a.n_items.split(','))}
ITEMS = {'gov': [f'gov_{i:02d}' for i in range(NI['gov'])], 'wiki': [f'wiki_{i:02d}' for i in range(NI['wiki'])],
         'json': [f'json_{i:03d}' for i in range(NI['json'])], 'niah': [f'niah_{i:03d}' for i in range(NI['niah'])]}
METRIC = {'gov': 'jsd_gov', 'wiki': 'jsd_wt2', 'json': 'json_exact', 'niah': 'niah_exact'}
CTX = {'gov': 8192, 'wiki': 2048, 'json': 16384, 'niah': 32768}
MODES = ('fake', 'packed')

runs = sorted(d for d in glob.glob(os.path.join(a.raw, '*')) if os.path.exists(os.path.join(d, 'info.json')))
R, INFO, SAN, NPZ = [], {}, {}, {}
for d in runs:
    info = json.load(open(os.path.join(d, 'info.json')))
    m = info['model']
    for cfg, rec in info.get('C', {}).items():
        prev = INFO.get((m, cfg), {})  # several runs of one cfg (e.g. a phase re-run): merge, keep every run's errors
        INFO[(m, cfg)] = dict({**prev, **rec}, run=','.join(x for x in (prev.get('run'), os.path.basename(d)) if x), gpu=info.get('gpu'),
                              host=info.get('host'), gs15_gpus=info.get('gs15_gpus'), torch=info.get('torch'),
                              transformers=info.get('transformers'), tf5_attn=info.get('tf5_attn'),
                              errors=prev.get('errors', []) + rec.get('errors', []))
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


def jclean(x):
    """exec_9 (launch_3 issue 3): nonfinite floats -> 'nan' / 'inf' / '-inf' strings (numpy scalars -> Python), so every
    file is strict JSON (json.dump(..., allow_nan=False))."""
    if isinstance(x, (float, np.floating)):
        x = float(x)
        return x if math.isfinite(x) else ('nan' if x != x else ('inf' if x > 0 else '-inf'))
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, dict):
        return {k: jclean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jclean(v) for v in x]
    return x


def jdumps(x):
    return json.dumps(jclean(x), allow_nan=False)


def jdump(x, path):
    json.dump(jclean(x), open(path, 'w'), indent=1, allow_nan=False)


def fnum(x, f='.5f'):
    """breakdown.md cell: a number, or 'undef' for None / a nonfinite string (exec_9)."""
    return format(x, f) if isinstance(x, (int, float)) and not isinstance(x, bool) else 'undef'


def fv(r):
    """A row's value as a float; a missing / non-numeric value is NaN (exec_9)."""
    v = r.get('value')
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else float('nan')


def kind_of(r):
    return r['corpus'] if r['phase'] == 'j' else r['phase']


# completeness against the expected configuration ids and item ids, both modes ---------------------------------------------
have = {(r['model'], r['cfg'], kind_of(r), r['item'], r['mode']) for r in R}
COV = {}
for m in sorted(set(EXPECT) | {r['model'] for r in R}):
    exp = EXPECT.get(m, [])
    miss = [(c, k, it, md) for c in exp for k in ITEMS for it in ITEMS[k] for md in MODES if (m, c, k, it, md) not in have]
    unexp = sorted({(r['cfg'], kind_of(r), r['item']) for r in R if r['model'] == m and
                    (r['cfg'] not in exp or r['item'] not in ITEMS[kind_of(r)])})
    # exec_9 (launch_3 issue 4): a (configuration, task) whose fake and packed rows share no expected item id has no
    # paired difference; it is listed and the model is incomplete (it is also counted in the missing rows above)
    nocommon = sorted(f'{c}/{k}' for c in exp for k in ITEMS
                      if not any((m, c, k, it, 'fake') in have and (m, c, k, it, 'packed') in have for it in ITEMS[k]))
    COV[m] = dict(expected_cfgs=exp, no_common_items=nocommon, expected_items={k: len(v) for k, v in ITEMS.items()},
                  n_expected_rows=len(exp) * sum(len(v) for v in ITEMS.values()) * 2, n_missing=len(miss),
                  missing_by_cfg_task={f'{c}/{k}': sum(1 for x in miss if x[0] == c and x[1] == k) for c in exp for k in ITEMS
                                       if any(x[0] == c and x[1] == k for x in miss)},
                  missing_examples=miss[:10], n_unexpected=len(unexp), unexpected_examples=unexp[:10],
                  complete=bool(exp) and not miss and not nocommon)
R = [r for r in R if r['cfg'] in EXPECT.get(r['model'], []) and r['item'] in ITEMS[kind_of(r)]]

# per_unit.jsonl ---------------------------------------------------------------------------------------------------------
with open(os.path.join(a.out, 'per_unit.jsonl'), 'w') as f:
    for r in sorted(R, key=lambda r: (r['model'], r['cfg'], r['item'], r['mode'])):
        kind = r['corpus'] if r['phase'] == 'j' else r['phase']
        f.write(jdumps(dict(metric=METRIC[kind], group=r['mode'], unit=f"{r['model']}/{r['cfg']}/{r['item']}", value=r['value'],
                                by=dict(model=r['model'], configuration=f"{r['model']}/{r['cfg']}", metric=METRIC[kind],
                                        context_length=CTX[kind]))) + '\n')
        if 'value_all512' in r:
            f.write(jdumps(dict(metric=METRIC[kind] + '_all512', group=r['mode'], unit=f"{r['model']}/{r['cfg']}/{r['item']}",
                                    value=r['value_all512'], by=dict(model=r['model'], configuration=f"{r['model']}/{r['cfg']}",
                                                                      metric=METRIC[kind] + '_all512', context_length=CTX[kind]))) + '\n')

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
        f.write(jdumps(rec) + '\n')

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


def nonfinite_leaves(x, path=''):
    """(path, value) of every nonfinite float in a nested dict / list (sanity.json written before exec_8)."""
    if isinstance(x, float):
        return [] if math.isfinite(x) else [(path, x)]
    if isinstance(x, dict):
        return [y for k, v in x.items() for y in nonfinite_leaves(v, f'{path}.{k}' if path else str(k))]
    if isinstance(x, list):
        return [y for i, v in enumerate(x) for y in nonfinite_leaves(v, f'{path}[{i}]')]
    return []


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
                # exec_9: a non-numeric / missing value enters the mean as NaN (c1 / c2 / c4 then name it), not a TypeError
                vals = [fv(r) for r in rr]
                e[mode] = dict(n=len(rr), mean=float(np.mean(vals)), nan=int(sum(r.get('nan', 0) for r in rr)),
                               mean_all512=(float(np.mean([r['value_all512'] for r in rr])) if all('value_all512' in r for r in rr) else None),
                               seconds=float(sum(r.get('seconds', 0) for r in rr)) if kind in ('json', 'niah') else
                               float(sum(r['seconds_batch'] / r['batch'] for r in rr)),
                               peak_GiB=float(max(r['peak_GiB'] for r in rr)))
                if kind in ('json', 'niah'):
                    e[mode]['mean_n_gen'] = float(np.mean([r['n_gen'] for r in rr]))
            if 'fake' in e and 'packed' in e:
                f_ = {r['item']: fv(r) for r in modes['fake']}; p_ = {r['item']: fv(r) for r in modes['packed']}
                common = sorted(set(f_) & set(p_))
                dd = [p_[i] - f_[i] for i in common]
                e['n_paired'] = len(common)
                e['diff'] = float(np.mean(dd)) if dd else None  # exec_9: zero common items -> undefined (None)
                if not common:
                    e['no_common_items'] = True
                if kind in ('gov', 'wiki'):
                    fm = float(np.mean([f_[i] for i in common])) if common else None
                    e['rel_diff'] = (float(np.mean(dd) / fm) if fm and math.isfinite(fm) and math.isfinite(float(np.mean(dd)))
                                     else None)
                    fa = {r['item']: r.get('value_all512') for r in modes['fake']}; pa = {r['item']: r.get('value_all512') for r in modes['packed']}
                    if all(fa[i] is not None and pa[i] is not None for i in common) and common:
                        fma = float(np.mean([fa[i] for i in common]))
                        e['rel_diff_all512'] = float(np.mean([pa[i] - fa[i] for i in common]) / fma) if fma else None
                else:
                    e['diff_pp'] = 100 * e['diff'] if e['diff'] is not None else None
                    e['ci95_pp'] = [100 * x if x is not None else None for x in boot_ci(dd)]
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
for m in sorted(EXPECT):
    cfgs = M.get(m, {})
    A = dict(per_config={}, coverage=COV[m])
    C4_EXTRA = []
    names = sorted(cfgs)
    # (1) ranking by J
    for kind in ('gov', 'wiki'):
        fx = [metrics[m][c].get(METRIC[kind], {}).get('fake', {}).get('mean') for c in names]
        px = [metrics[m][c].get(METRIC[kind], {}).get('packed', {}).get('mean') for c in names]
        ok = [i for i in range(len(names)) if fx[i] is not None and px[i] is not None]
        nonfin = [(names[i], md, v[i]) for i in ok for md, v in (('fake', fx), ('packed', px)) if not math.isfinite(v[i])]
        if nonfin:  # exec_8: ranking undefined; no rank of a NaN
            A[f'c1_rank_{kind}'] = dict(n_cfg=len(ok), unevaluable=True, nonfinite_mean_J=[list(x) for x in nonfin], identical=None,
                                        tau_b=None, rank_fake=None, rank_packed=None, order_fake=None, order_packed=None, pass_=False)
            C4_EXTRA.extend(dict(source=f'c1_rank_{kind}', cfg=c_, mode=md, what=f'mean {METRIC[kind]} nonfinite', value=v)
                            for c_, md, v in nonfin)
            continue
        fx2 = [fx[i] for i in ok]; px2 = [px[i] for i in ok]
        rf, rp = rankdata(fx2, method='min'), rankdata(px2, method='min')  # tie-aware ranks
        same = bool(len(ok) > 0 and np.array_equal(rf, rp))
        t = tau_b(fx2, px2) if len(ok) > 1 else None
        A[f'c1_rank_{kind}'] = dict(n_cfg=len(ok), identical=bool(same), tau_b=t, rank_fake=[int(x) for x in rf], rank_packed=[int(x) for x in rp],
                                    order_fake=[names[ok[i]] for i in np.argsort(fx2)], order_packed=[names[ok[i]] for i in np.argsort(px2)],
                                    pass_=bool(same or (t is not None and t >= 0.9)))
    # (2) relative J difference
    worst, undef = [], []
    for c in EXPECT[m]:  # exec_8: every expected configuration x corpus needs a finite ratio
        for kind in ('gov', 'wiki'):
            e = metrics.get(m, {}).get(c, {}).get(METRIC[kind], {})
            r_ = e.get('rel_diff')
            if r_ is not None and math.isfinite(r_):
                A['per_config'].setdefault(c, {})[f'c2_rel_{kind}'] = r_
                worst.append((abs(r_), c, kind, r_))
            else:
                A['per_config'].setdefault(c, {})[f'c2_rel_{kind}'] = None
                why = ('no paired rows' if 'n_paired' not in e else
                       f"fake mean J = {e.get('fake', {}).get('mean')}, packed mean J = {e.get('packed', {}).get('mean')}: ratio undefined")
                undef.append((c, kind, None, why))
    A['c2_rel_J'] = dict(max_abs=max(worst)[0] if worst else None, worst=[w[1:] for w in sorted(worst, reverse=True)[:5]],
                         fails=[w[1:] for w in worst if w[0] > 0.02] + undef, undefined=undef,
                         pass_=bool(worst) and not undef and all(w[0] <= 0.02 for w in worst))
    # (3) exact match
    for kind in ('json', 'niah'):
        fails, rows = [], {}
        for c in names:
            e = metrics[m][c].get(METRIC[kind])
            if not e or 'diff_pp' not in e:
                continue
            lo, hi = e['ci95_pp']
            d_ = e['diff_pp']
            # exec_9: undefined (no common items) or nonfinite difference / interval -> fails with the reason
            defined = all(isinstance(x, (int, float)) and math.isfinite(x) for x in (d_, lo, hi))
            ok = bool(defined and abs(d_) <= 1.5 and lo <= 0 <= hi)
            rows[c] = dict(fake=e['fake']['mean'], packed=e['packed']['mean'], diff_pp=d_, ci95_pp=e['ci95_pp'], n_paired=e['n_paired'],
                           undefined=None if defined else ('no common items' if not e['n_paired'] else 'nonfinite difference / interval'),
                           pass_=ok)
            A['per_config'].setdefault(c, {})[f'c3_{kind}'] = rows[c]
            if not ok:
                fails.append(c)
        # pairwise ranking where fake separates
        sep, flips = [], []
        items = {}
        for c in names:
            mm = M[m][c].get(kind, {})
            if 'fake' in mm and 'packed' in mm:
                items[c] = ({r['item']: fv(r) for r in mm['fake']}, {r['item']: fv(r) for r in mm['packed']})
        cs = sorted(items)
        for i in range(len(cs)):
            for j in range(i + 1, len(cs)):
                fi, pi = items[cs[i]]; fj, pj = items[cs[j]]
                com = sorted(set(fi) & set(fj) & set(pi) & set(pj))
                if not com:
                    continue
                dfk = [fi[k] - fj[k] for k in com]
                lo, hi = boot_ci(dfk)
                if lo is not None and math.isfinite(lo) and math.isfinite(hi) and (lo > 0 or hi < 0):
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
    rowbad = sorted({(r['cfg'], kind_of(r), r['mode']) for r in R if r['model'] == m and
                     not math.isfinite(fv(r))})
    san = []
    for (mm, c), sv in sorted(SAN.items()):
        if mm != m:
            continue
        san.extend({**x, 'cfg': c} for x in sv.get('nonfinite', []))  # exec_9 (launch_3 issue 2): x carries cfg already
        if not sv.get('nonfinite'):
            san.extend(dict(cfg=c, what=f'sanity.json {pth}', value=v) for pth, v in nonfinite_leaves(sv))
    for (mm, c), rec in sorted(INFO.items()):
        if mm == m and (m, c) not in SAN:
            san.extend(dict(cfg=c, what=f'info.json sanity {pth}', value=v) for pth, v in nonfinite_leaves(rec.get('sanity') or {}))
    A['c4_no_error_nan'] = dict(errors=[(c, e.get('phase'), e.get('error')) for c, e in errs], nan=nans,
                                nonfinite_row_values=[list(x) for x in rowbad], sanity_nonfinite=san, nonfinite_mean_J=C4_EXTRA,
                                failing_cfgs=sorted({c for c, _ in errs} | {x[0] for x in nans} | {x[0] for x in rowbad} |
                                                    {x['cfg'] for x in san} | {x['cfg'] for x in C4_EXTRA}),
                                pass_=not errs and not nans and not rowbad and not san and not C4_EXTRA)
    A['n_cfg'] = len(names)
    A['complete'] = COV[m]['complete']
    A['c0_complete'] = dict(n_missing=COV[m]['n_missing'], missing_by_cfg_task=COV[m]['missing_by_cfg_task'],
                            no_common_items=COV[m]['no_common_items'], pass_=COV[m]['complete'])
    for k, v in A.items():  # a criterion passes only on a complete model
        if isinstance(v, dict) and 'pass_' in v and k != 'c0_complete':
            v['pass_computed'] = v['pass_']; v['pass_'] = bool(v['pass_'] and A['complete'])
    acc[m] = A
jdump(metrics, os.path.join(a.out, 'metrics.json'))
jdump(acc, os.path.join(a.out, 'acceptance.json'))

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
            if kind in ('gov', 'wiki'):
                rel = f"{fnum(100 * e['rel_diff'], '+.2f')}%" if e.get('rel_diff') is not None else 'undef'
            else:
                ci = e.get('ci95_pp') or [None, None]
                rel = f"[{fnum(ci[0], '+.1f')}, {fnum(ci[1], '+.1f')}]"
            L.append(f"| {m} | {c} | {k} ({CTX[kind]}) | {e['n_paired']} | {fnum(e['fake']['mean'])} | {fnum(e['packed']['mean'])} | {fnum(e['diff'], '+.5f')} | {rel} | "
                     f"{e['n_diverged']} | {fnum(e['fake']['seconds'], '.0f')} / {fnum(e['packed']['seconds'], '.0f')} | {fnum(e['fake']['peak_GiB'], '.1f')} / {fnum(e['packed']['peak_GiB'], '.1f')} |")
open(os.path.join(a.out, 'breakdown.md'), 'w').write('\n'.join(L) + '\n')
# acceptance rows for score.py (metric 'acceptance', group = model, value 1 pass / 0 fail) -----------------------------------
with open(os.path.join(a.out, 'per_unit.jsonl'), 'a') as f:
    def arow(m, unit, ok, cfg='all', crit='', ctx='all'):
        f.write(jdumps(dict(metric='acceptance', group=m, unit=f'{m}/{unit}', value=1.0 if ok else 0.0,
                                by=dict(model=m, configuration=f'{m}/{cfg}', metric=f'acceptance_{crit}', context_length=ctx))) + '\n')
    for m, A in acc.items():
        arow(m, 'c0_complete', A['c0_complete']['pass_'], crit='c0_complete')
        for kind in ('gov', 'wiki'):
            arow(m, f'c1_rank_{kind}', A[f'c1_rank_{kind}']['pass_'] if f'c1_rank_{kind}' in A else False, crit='c1_rank', ctx=CTX[kind])
        for c in EXPECT[m]:  # c2 per configuration and corpus; c3 per configuration and task (missing = fail)
            for kind in ('gov', 'wiki'):
                v = A['per_config'].get(c, {}).get(f'c2_rel_{kind}')
                arow(m, f'c2_rel_J/{kind}/{c}', v is not None and abs(v) <= 0.02 and A['complete'], cfg=c, crit='c2_rel_J', ctx=CTX[kind])
            for kind in ('json', 'niah'):
                v = A['per_config'].get(c, {}).get(f'c3_{kind}')
                arow(m, f'c3_exact/{kind}/{c}', bool(v and v['pass_'] and A['complete']), cfg=c, crit='c3_exact', ctx=CTX[kind])
        for kind in ('json', 'niah'):
            arow(m, f'c3_order/{kind}', bool(f'c3_{kind}' in A and not A[f'c3_{kind}']['flipped_pairs'] and A['complete']),
                 crit='c3_order', ctx=CTX[kind])
        arow(m, 'c4_no_error_nan', A['c4_no_error_nan']['pass_'], crit='c4_no_error_nan')

done = dict(runs=[os.path.basename(d) for d in runs], n_rows=len(R), models={m: sorted(c) for m, c in M.items()},
            expected=EXPECT, items={k: len(v) for k, v in ITEMS.items()}, complete={m: COV[m]['complete'] for m in EXPECT})
if os.path.exists(os.path.join(a.out, 'finalize.done')):
    os.remove(os.path.join(a.out, 'finalize.done'))
if all(COV[m]['complete'] for m in EXPECT):
    jdump(done, os.path.join(a.out, 'finalize.done'))
else:
    print('INCOMPLETE: ' + json.dumps({m: dict(n_missing=COV[m]['n_missing'], by=COV[m]['missing_by_cfg_task'],
                                                n_unexpected=COV[m]['n_unexpected']) for m in COV})[:2000])
print(json.dumps({m: {k: v.get('pass_') for k, v in A.items() if isinstance(v, dict) and 'pass_' in v} for m, A in acc.items()}))
