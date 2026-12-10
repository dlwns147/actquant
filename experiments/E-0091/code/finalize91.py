"""E-0091 finalize: raw rows (<raw>/{dense,hybrid}/<arm>.jsonl) -> <res>/per_unit.jsonl, outputs.jsonl, metrics.json, tables.md.
  python code/finalize91.py --raw <dir> --res <dir>          (cwd = experiments/E-0091)
per_unit: metric score (official metric, capped -> 0) / score_raw (official metric, cap rule not applied) / tokens / cap; group "<model>:<arm>"; unit = item id; by {model, task, L, tier}.
Tables (prereg Report): per model x task x L x arm: score, output tokens mean / median, cap rate, failure types; gap(arm) = FP - arm per
output tier (items of the tier pooled; paired 95% bootstrap over items); change of the gap between tiers (difference of gaps, each tier
resampled on its own, same model and L); html_to_tsv recall of the first / second half of the gold rows; 2 largest-loss examples per arm."""
import argparse, collections, glob, json, os, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tasks91 as T
ap = argparse.ArgumentParser(); ap.add_argument('--raw', required=True); ap.add_argument('--res', required=True); ap.add_argument('--boot', type=int, default=2000)
a = ap.parse_args(); os.makedirs(a.res, exist_ok=True)
FP = dict(dense='fp16', hybrid='fp'); TIERS = ['short', 'medium', 'long']
rng = np.random.default_rng(91091)


def loop(g, w=20, k=3):
    """A w-token chunk of the last 400 generated tokens repeated >= k times (degenerate repetition)."""
    t = g[-400:]
    if len(t) < w * k: return False
    c = collections.Counter(tuple(t[i:i + w]) for i in range(0, len(t) - w + 1))
    return max(c.values()) >= k


def ftype(r, s):
    if r['hit_cap']: return 'capped_loop' if loop(r['gen_ids']) else 'capped'
    if not r['text'].strip(): return 'empty'
    t = r['task']
    if t in ('vt', 'mk3'): return 'correct' if s['raw'] == 1 else ('partial' if s['raw'] > 0 else 'wrong')
    if t.startswith('qa'):
        if s['raw'] == 1: return 'correct'
        q = {l for l in T_LABELS[t] if l in (r.get('question') or '').lower()}      # official compare_answers: labels in the question never count
        lab = {l for l in T_LABELS[t] if l in r['text'].lower().split('.')[0]} - q
        return 'no_label' if not lab else ('multi_label' if len(lab) > 1 else 'wrong_label')
    if s['extraction'] == 0: return 'parse_fail'
    if s['raw'] == 1: return 'perfect'
    if s['precision'] == 1: return 'missing_rows'
    if s['recall'] == 1: return 'extra_rows'
    return 'wrong_rows'


from babilong.metrics import TASK_LABELS as T_LABELS
rows = []
for fn in sorted(glob.glob(f'{a.raw}/*/*.jsonl')):
    if fn.endswith('timing.jsonl'): continue
    seen = set()
    for l in open(fn):
        r = json.loads(l)
        if r['id'] in seen: continue
        seen.add(r['id']); rows.append(r)
items = {}
for m in ('dense', 'hybrid'):
    for sm in ('', 'smoke_'):
        p = f'/SSD/actquant_rloop/E-0091/items/{sm}{m}.json'
        if os.path.exists(p):
            for x in json.load(open(p)): items[(m, x['id'])] = x
pu = open(f'{a.res}/per_unit.jsonl', 'w'); ou = open(f'{a.res}/outputs.jsonl', 'w'); D = {}
for r in rows:
    it = items[(r['model'], r['id'])]; it = dict(it, task=r['task']); s = T.score(it, r['text'], r['hit_cap']); ft = ftype(r, s)
    by = dict(model=r['model'], task=r['task'], L=r['L'], tier=r['tier']); g = f"{r['model']}:{r['arm']}"
    for met, v in (('score', s['value']), ('score_raw', s['raw']), ('tokens', r['n_tokens']), ('cap', float(r['hit_cap']))):
        pu.write(json.dumps(dict(metric=met, group=g, unit=r['id'], value=v, by=by)) + '\n')
    mg = np.array(r['margins'], dtype=float); lp = np.array(r['lps'], dtype=float)
    o = dict(model=r['model'], arm=r['arm'], task=r['task'], L=r['L'], tier=r['tier'], id=r['id'], score=s, type=ft, n_tokens=r['n_tokens'], hit_cap=r['hit_cap'],
             prompt_len=r['prompt_len'], first_margin=r.get('first_margin'), margin_mean=float(mg.mean()) if len(mg) else None, margin_min=float(mg.min()) if len(mg) else None,
             n_margin_lt1=int((mg < 1).sum()), lp_mean=float(lp.mean()) if len(lp) else None, gold=r['gold'][0][:300], text=r['text'] if len(r['text']) < 4000 else r['text'][:4000] + ' [...]')
    ou.write(json.dumps(o) + '\n'); D[(r['model'], r['arm'], r['id'])] = o
pu.close(); ou.close()


def boot_paired(d):
    d = np.asarray(d, float)
    if len(d) == 0: return [None, None]
    b = d[rng.integers(0, len(d), (a.boot, len(d)))].mean(1); return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


M = {}; T_ = []; arms = sorted({(k[0], k[1]) for k in D})
cells = sorted({(o['model'], o['task'], o['L']) for o in D.values()}, key=lambda c: (c[0], list(T.CAPS).index(c[1]), c[2]))
T_.append('## Per model x task x L x arm\n\n| model | task | L | arm | n | score | score_raw (no cap rule) | tok mean | tok med | cap | failure types |\n|---|---|---|---|---|---|---|---|---|---|---|')
for (m, t, L) in cells:
    for (mm, arm) in arms:
        if mm != m: continue
        os_ = [o for o in D.values() if o['model'] == m and o['arm'] == arm and o['task'] == t and o['L'] == L]
        if not os_: continue
        sc = np.array([o['score']['value'] for o in os_]); e_raw = float(np.mean([o['score']['raw'] for o in os_])); tk = np.array([o['n_tokens'] for o in os_]); cp = np.mean([o['hit_cap'] for o in os_])
        ty = dict(collections.Counter(o['type'] for o in os_)); e = dict(n=len(os_), score=float(sc.mean()), score_raw=e_raw, tok_mean=float(tk.mean()), tok_med=float(np.median(tk)), cap=float(cp), types=ty)
        if t.startswith('html'):
            h1 = [o['score']['halves']['first'] for o in os_ if o['score'].get('halves')]; h2 = [o['score']['halves']['second'] for o in os_ if o['score'].get('halves') and o['score']['halves']['second'] is not None]
            e.update(first_half=float(np.mean(h1)) if h1 else None, second_half=float(np.mean(h2)) if h2 else None,
                     precision=float(np.mean([o['score']['precision'] for o in os_])), recall=float(np.mean([o['score']['recall'] for o in os_])))
        M[f'{m}|{t}|{L}|{arm}'] = e
        T_.append(f"| {m} | {t} | {L} | {arm} | {e['n']} | {e['score']:.3f} | {e['score_raw']:.3f} | {e['tok_mean']:.0f} | {e['tok_med']:.0f} | {e['cap']:.2f} | {ty} |")
T_.append('\n## gap(arm) = FP - arm per output tier (paired bootstrap 95% over items; tier pools its tasks)\n\n| model | L | tier | arm | n | FP | arm | gap | 95% |\n|---|---|---|---|---|---|---|---|---|')
G = {}
for (m, arm) in arms:
    if arm == FP[m]: continue
    for L in sorted({o['L'] for o in D.values() if o['model'] == m}):
        for tr in TIERS:
            ids = [o['id'] for o in D.values() if o['model'] == m and o['arm'] == arm and o['L'] == L and o['tier'] == tr and (m, FP[m], o['id']) in D]
            if not ids: continue
            f = np.array([D[(m, FP[m], i)]['score']['value'] for i in ids]); x = np.array([D[(m, arm, i)]['score']['value'] for i in ids]); d = f - x
            G[(m, arm, L, tr)] = d; ci = boot_paired(d)
            M[f'gap|{m}|{arm}|{L}|{tr}'] = dict(n=len(ids), fp=float(f.mean()), arm=float(x.mean()), gap=float(d.mean()), ci=ci)
            T_.append(f"| {m} | {L} | {tr} | {arm} | {len(ids)} | {f.mean():.3f} | {x.mean():.3f} | {d.mean():+.3f} | [{ci[0]:+.3f}, {ci[1]:+.3f}] |")
T_.append('\n## Change of the gap between tiers (gap(later) - gap(earlier); each tier resampled on its own)\n\n| model | L | arm | tiers | diff | 95% |\n|---|---|---|---|---|---|')
for (m, arm, L, tr), d in sorted(G.items(), key=lambda kv: str(kv[0])):
    for tr2 in TIERS[TIERS.index(tr) + 1:]:
        d2 = G.get((m, arm, L, tr2))
        if d2 is None: continue
        b = d2[rng.integers(0, len(d2), (a.boot, len(d2)))].mean(1) - d[rng.integers(0, len(d), (a.boot, len(d)))].mean(1)
        v = float(d2.mean() - d.mean()); ci = [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
        M[f'gapdiff|{m}|{arm}|{L}|{tr}->{tr2}'] = dict(diff=v, ci=ci, n=[len(d), len(d2)])
        T_.append(f"| {m} | {L} | {arm} | {tr} -> {tr2} | {v:+.3f} | [{ci[0]:+.3f}, {ci[1]:+.3f}] |")
T_.append('\n## html_to_tsv by output position (recall of the first / second half of the gold rows)\n\n| model | task | L | arm | first half | second half | precision | recall |\n|---|---|---|---|---|---|---|---|')
for k, e in M.items():
    if '|html' in k and not k.startswith(('gap', 'gapdiff')):
        m, t, L, arm = k.split('|'); f = lambda v: 'NA' if v is None else f'{v:.3f}'
        T_.append(f"| {m} | {t} | {L} | {arm} | {f(e['first_half'])} | {f(e['second_half'])} | {e['precision']:.3f} | {e['recall']:.3f} |")
T_.append('\n## Largest-loss examples (2 per model x arm: FP score - arm score, then longer output)\n')
for (m, arm) in arms:
    if arm == FP[m]: continue
    os_ = [o for o in D.values() if o['model'] == m and o['arm'] == arm and (m, FP[m], o['id']) in D]
    os_.sort(key=lambda o: (D[(m, FP[m], o['id'])]['score']['value'] - o['score']['value'], o['n_tokens']), reverse=True)
    for o in os_[:2]:
        f = D[(m, FP[m], o['id'])]
        T_.append(f"- **{m} {arm}** `{o['id']}` FP {f['score']['value']:.3f} ({f['type']}, {f['n_tokens']} tok, first margin {f['first_margin']}) vs arm {o['score']['value']:.3f} "
                  f"({o['type']}, {o['n_tokens']} tok, first margin {o['first_margin']}, mean margin {o['margin_mean']:.2f}, tokens with margin<1: {o['n_margin_lt1']})\n"
                  f"  - gold: `{o['gold'][:160]!r}`\n  - FP: `{f['text'][:240]!r}`\n  - arm: `{o['text'][:240]!r}`")
json.dump(dict(metrics=M, n_rows=len(rows)), open(f'{a.res}/metrics.json', 'w'), indent=1)
open(f'{a.res}/tables.md', 'w').write('\n'.join(T_) + '\n'); print('\n'.join(T_[:3]), f'\n[finalize91] rows {len(rows)}')
