"""E-0048: steps_<model>.jsonl (parity.py) -> per_unit.jsonl, metrics.json (acceptance per model x configuration x arm),
outputs.jsonl (texts, mismatches, signals). Runs on the login node (small JSON only).
  python3 aggregate.py <parity dir> <results dir>"""
import json, os, sys
from collections import defaultdict

src, dst = sys.argv[1], sys.argv[2]
os.makedirs(dst, exist_ok=True)
rows = []
for dp, _, fs in sorted(os.walk(src)):
    for f in sorted(fs):
        if f.startswith('steps_') and f.endswith('.jsonl'):
            for ln in open(os.path.join(dp, f)):
                if ln.strip():
                    rows.append(json.loads(ln))
# last record wins per (model, config, unit, arm)
uniq = {}
for r in rows:
    uniq[(r['model'], r['config'], r['unit'], r['arm'])] = r
rows = list(uniq.values())


def cfgd(c):
    b, g, s, t = c.split('_')
    return dict(bits=int(b[1:]), group=int(g[1:]), sink=int(s[1:]), think=int(t[1:]))


PU = open(os.path.join(dst, 'per_unit.jsonl'), 'w')
OU = open(os.path.join(dst, 'outputs.jsonl'), 'w')
agg = defaultdict(lambda: dict(steps=0, agree=0, dlp=0.0, n=0, ident=0, nonfinite=0, errors=0, err_types=defaultdict(int),
                               tok_s=[], fake_tok_s=[], peak=[], fake_peak=[], mism_margin=defaultdict(int), dlp_max=0.0,
                               maxdlogit=0.0, s32=0, agree32=0, dlp32=0.0, ident32=0, n32=0))
for r in rows:
    if r['arm'] == 'fake':
        continue
    key = (r['model'], r['config'], r['arm'])
    A = agg[key]
    by = dict(model=r['model'], config=r['config'], **cfgd(r['config']), task=r.get('task'), L=r.get('L'))
    uid = f"{r['model']}|{r['config']}|{r['unit']}"
    if r.get('error'):
        A['errors'] += 1; A['err_types'][r['error'].split('(')[0]] += 1
        OU.write(json.dumps(dict(unit=uid, arm=r['arm'], error=r['error'])) + '\n')
        continue
    tf, ta = r['fake_tokens'], r['arm_top1']
    n = len(tf)
    ag = [int(x == y) for x, y in zip(tf, ta)]
    dlp = [abs(x - y) for x, y in zip(r['lp_fake'], r['lp_arm'])]
    mism = [i for i, v in enumerate(ag) if not v]
    A['steps'] += n; A['agree'] += sum(ag); A['dlp'] += sum(dlp); A['n'] += 1; A['ident'] += int(not mism)
    A['nonfinite'] += r['nonfinite']; A['dlp_max'] = max(A['dlp_max'], max(dlp)); A['maxdlogit'] = max(A['maxdlogit'], max(r['max_dlogit']))
    A['tok_s'].append(r['rec']['tok_per_s']); A['fake_tok_s'].append(r['fake']['tok_per_s'])
    A['peak'].append(r['rec']['peak_GiB']); A['fake_peak'].append(r['fake']['peak_GiB'])
    v32 = r.get('vs_fake32')
    if v32:
        a32 = [int(x == y) for x, y in zip(v32['top1'], ta)]
        d32 = [abs(x - y) for x, y in zip(v32['lp32'], r['lp_arm'])]
        A['s32'] += n; A['agree32'] += sum(a32); A['dlp32'] += sum(d32); A['n32'] += 1; A['ident32'] += int(all(a32))
        for metric, val in (('tf_top1_agree_vs_fake32', sum(a32) / n), ('dlogp_abs_mean_vs_fake32', sum(d32) / n)):
            PU.write(json.dumps(dict(metric=metric, group=r['arm'], unit=uid, value=val, by=by)) + '\n')
    for i in mism:
        m = r['margin_fake'][i]
        A['mism_margin']['<=0.125' if m <= 0.125 + 1e-6 else '<=0.5' if m <= 0.5 else '>0.5'] += 1
    for metric, val in (('tf_top1_agree', sum(ag) / n), ('dlogp_abs_mean', sum(dlp) / n), ('greedy_identical', float(not mism)),
                        ('max_dlogit', max(r['max_dlogit']))):
        PU.write(json.dumps(dict(metric=metric, group=r['arm'], unit=uid, value=val, by=by)) + '\n')
    alm = r.get('attn_logit_max')
    OU.write(json.dumps(dict(
        unit=uid, arm=r['arm'], task=r.get('task'), L=r.get('L'), n_tokens=n, fake_text=r['fake_text'], arm_text=r['arm_text'],
        answer=r.get('answer'), fake_exact=(r.get('answer') in r['fake_text']) if r.get('answer') else None,
        first_mismatch=mism[0] if mism else None, mismatch_steps=mism, mismatch_margin=[r['margin_fake'][i] for i in mism],
        mismatch_tokens=[(tf[i], ta[i]) for i in mism], lp_fake=r['lp_fake'], lp_arm=r['lp_arm'], max_dlogit=r['max_dlogit'],
        attn_logit_max_per_layer=[max(col) for col in zip(*alm)] if alm else None,
        tok_per_s=r['rec']['tok_per_s'], fake_tok_per_s=r['fake']['tok_per_s'], peak_GiB=r['rec']['peak_GiB'],
        fake_peak_GiB=r['fake']['peak_GiB'], nonfinite=r['nonfinite'])) + '\n')

out = {}
for (m, c, arm), A in sorted(agg.items()):
    k = f'{m}|{c}|{arm}'
    agree = A['agree'] / A['steps'] if A['steps'] else None
    dlp = A['dlp'] / A['steps'] if A['steps'] else None
    ident = A['ident'] / A['n'] if A['n'] else None
    med = lambda x: sorted(x)[len(x) // 2] if x else None  # noqa: E731
    out[k] = dict(model=m, config=c, arm=arm, prompts=A['n'], errors=A['errors'], err_types=dict(A['err_types']),
                  tf_top1_agree=agree, dlogp_abs_mean=dlp, dlogp_abs_max=A['dlp_max'], greedy_identical=ident,
                  max_dlogit=A['maxdlogit'], nonfinite_steps=A['nonfinite'], mismatch_by_fake_margin=dict(A['mism_margin']),
                  tok_s_median=med(A['tok_s']), fake_tok_s_median=med(A['fake_tok_s']), peak_GiB_max=max(A['peak']) if A['peak'] else None,
                  fake_peak_GiB_max=max(A['fake_peak']) if A['fake_peak'] else None,
                  vs_fake32=dict(n=A['n32'], tf_top1_agree=A['agree32'] / A['s32'] if A['s32'] else None,
                                 dlogp_abs_mean=A['dlp32'] / A['s32'] if A['s32'] else None,
                                 all_steps_agree=A['ident32'] / A['n32'] if A['n32'] else None),
                  accept=bool(A['n'] and not A['errors'] and not A['nonfinite'] and agree >= 0.995 and dlp <= 0.01 and ident >= 0.95))
json.dump(out, open(os.path.join(dst, 'metrics.json'), 'w'), indent=1)
print(f"{'model|config|arm':34s} {'n':>3s} {'agree':>7s} {'|dlp|':>7s} {'ident':>6s} {'maxdl':>6s} {'err':>3s} {'nf':>3s} acc  mism(margin) tok/s(arm/fake) | vs fake32: agree |dlp| ident")
for k, v in out.items():
    f = lambda x, d=4: '-' if x is None else f'{x:.{d}f}'  # noqa: E731
    print(f"{k:34s} {v['prompts']:3d} {f(v['tf_top1_agree'])} {f(v['dlogp_abs_mean'])} {f(v['greedy_identical'], 3)} {f(v['max_dlogit'], 2)} "
          f"{v['errors']:3d} {v['nonfinite_steps']:3d} {'Y' if v['accept'] else 'n'}    {v['mismatch_by_fake_margin']} {f(v['tok_s_median'], 1)}/{f(v['fake_tok_s_median'], 1)} | {f(v['vs_fake32']['tf_top1_agree'])} {f(v['vs_fake32']['dlogp_abs_mean'])} {f(v['vs_fake32']['all_steps_agree'], 3)}")
