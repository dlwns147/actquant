"""E-0093 step 5 (e) Q-023 check: fixed hybrid (pad-aware, hybrid93.py) vs E-0090's padded rows, same 50 items (shard 0), same
seeds, B = 50, cap 32K, arms kv2 / kv4. Scoring = E-0090's (E-0087 finalize87.score: capped runs score 0).
Paired per item (fixed - padded): accuracy, finish, cap rate; bootstrap 95% interval (10,000 resamples, seed 0) and two-sided
sign test; per level; tokens; first position where the generated token streams differ; failure types; examples.
  python cmp93.py --fixed $RAW93/hyb --padded /SSD/actquant_rloop/E-0090/raw --out $E93/results/hyb     (E-0090 env)"""
import argparse, collections, json, os, sys
import numpy as np
sys.path.insert(0, '/SSD/actquant_rloop/work/rloop/experiments/E-0087/code')
from finalize87 import score
from scipy.stats import binomtest
from transformers import AutoTokenizer
ap = argparse.ArgumentParser(); ap.add_argument('--fixed', required=True); ap.add_argument('--padded', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--arms', default='kv2,kv4'); ap.add_argument('--shard', type=int, default=0); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
CAP = 32768; tok = AutoTokenizer.from_pretrained(os.environ['M4B'])


def load(fn):
    R = {}
    for l in open(fn):
        x = json.loads(l); r = score(x, CAP, tok)
        x.update(acc=int(r['correct']), ftype=r['ftype'], answer=r['answer'], cap_hit=int(r['hit_cap']), finish=int(r['ftype'] in ('correct', 'wrong_answer')))
        R[x['id']] = x
    return R


def paired(d):
    d = np.asarray(d, float); bs = d[np.random.default_rng(0).integers(0, len(d), (10000, len(d)))].mean(1); w, l = int((d > 0).sum()), int((d < 0).sum())
    return dict(n=len(d), diff=float(d.mean()), lo=float(np.quantile(bs, .025)), hi=float(np.quantile(bs, .975)), fixed_only=w, padded_only=l, sign_p=float(binomtest(w, w + l).pvalue) if w + l else 1.0)


res, L = {}, ['# E-0093 (e): fixed (pad-aware) vs padded hybrid, E-0090 shard 0 (50 items), B = 50, cap 32K', '']
for arm in a.arms.split(','):
    F = load(f'{a.fixed}/{arm}_s{a.shard}.jsonl'); P = load(f'{a.padded}/{arm}_s{a.shard}.jsonl'); ids = sorted(set(F) & set(P))
    assert len(ids) == len(F) == len(P), (arm, len(F), len(P), len(ids))
    out = dict(n=len(ids))
    for mt in ('acc', 'finish', 'cap_hit'):
        out[mt] = dict(fixed=float(np.mean([F[i][mt] for i in ids])), padded=float(np.mean([P[i][mt] for i in ids])), paired=paired([F[i][mt] - P[i][mt] for i in ids]))
    div = []
    for i in ids:
        f, p = F[i]['gen_ids'], P[i]['gen_ids']; k = next((j for j, (u, v) in enumerate(zip(f, p)) if u != v), None)
        div.append(k if k is not None else (None if len(f) == len(p) else min(len(f), len(p))))
    out['identical_streams'] = sum(d is None for d in div); dv = [d for d in div if d is not None]
    out['first_divergence'] = dict(min=min(dv) if dv else None, median=float(np.median(dv)) if dv else None, max=max(dv) if dv else None)
    out['tokens'] = dict(fixed_mean=float(np.mean([F[i]['n_tokens'] for i in ids])), padded_mean=float(np.mean([P[i]['n_tokens'] for i in ids])),
                         fixed_median=float(np.median([F[i]['n_tokens'] for i in ids])), padded_median=float(np.median([P[i]['n_tokens'] for i in ids])))
    out['ftypes'] = dict(fixed=dict(collections.Counter(F[i]['ftype'] for i in ids)), padded=dict(collections.Counter(P[i]['ftype'] for i in ids)))
    out['by_level'] = {lv: dict(n=len(s), fixed=float(np.mean([F[i]['acc'] for i in s])), padded=float(np.mean([P[i]['acc'] for i in s])))
                       for lv in sorted({F[i]['level'] for i in ids}) for s in [[i for i in ids if F[i]['level'] == lv]]}
    out['margins'] = dict(fixed_median=float(np.median([np.median(F[i]['margins']) for i in ids])), padded_median=float(np.median([np.median(P[i]['margins']) for i in ids])))
    out['discordant'] = [dict(id=i, level=F[i]['level'], fixed=F[i]['ftype'], padded=P[i]['ftype'], fixed_answer=F[i]['answer'], padded_answer=P[i]['answer'], gold=F[i]['gold'],
                              tokens=(F[i]['n_tokens'], P[i]['n_tokens']), fixed_tail=F[i]['text'][-300:], padded_tail=P[i]['text'][-300:]) for i in ids if F[i]['acc'] != P[i]['acc']]
    res[arm] = out
    pp = lambda d: f"{100 * d['diff']:+.1f} [{100 * d['lo']:+.1f}, {100 * d['hi']:+.1f}] {d['fixed_only']}/{d['padded_only']} p={d['sign_p']:.3g}"
    L += [f'## {arm} (n {len(ids)})', '', '| metric | fixed | padded | fixed - padded (points, 95% bootstrap; fixed-only / padded-only; sign p) |', '|---|---|---|---|']
    for mt in ('acc', 'finish', 'cap_hit'):
        L.append(f"| {mt} | {100 * out[mt]['fixed']:.1f} | {100 * out[mt]['padded']:.1f} | {pp(out[mt]['paired'])} |")
    L += ['', f"identical token streams: {out['identical_streams']} / {len(ids)}; first divergence position {out['first_divergence']}; tokens {out['tokens']}",
          f"failure types fixed {out['ftypes']['fixed']} / padded {out['ftypes']['padded']}; per level acc {out['by_level']}; median per-item margin {out['margins']}", '']
json.dump(res, open(f'{a.out}/cmp.json', 'w'), indent=1); open(f'{a.out}/cmp.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
