"""E-0091 rev 5 finalize: raw rows <raw>/{dense,hybrid}/<arm>.jsonl -> <res>/per_unit.jsonl, outputs.jsonl, metrics.json, tables.md.
  python code/finalize5.py --raw <dir> --res <dir> [--items r5|r5_smoke]          (cwd = experiments/E-0091)
Score = official scorer on every returned prediction (truncated included): cell A html_to_tsv row F1, cell B countdown accuracy. finish = stopped
within the cell's budget (separate endpoint). split: 'pilot' = timing items (order 0-7), 'main' = the rest (order >= 8); gaps / orderings use
'main' only (prereg review 5); smoke items have split 'smoke'.
per_unit: metric score / finish / tokens; group "<model>:<arm>"; unit = item id; split; by {model, cell}.
Tables per model x cell x arm x split: n, score, finish rate, output tokens mean / median, failure types; A: precision, recall, recall of the
first / second half of the gold rows; B: official partial accuracy, generated / gold-trace token ratio, outcome split (correct with a search
trace / correct without one / wrong finished / capped). Paired FP - arm on 'main' with 95% bootstrap (A: by website, cluster; B: by item);
paired generated-length ratio arm / FP (B); arm ordering per cell ('main'); 2 largest-loss examples per arm with signals."""
import argparse, collections, glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import score5 as S
ap = argparse.ArgumentParser(); ap.add_argument('--raw', required=True); ap.add_argument('--res', required=True); ap.add_argument('--items', default='r5')
ap.add_argument('--boot', type=int, default=4000); a = ap.parse_args(); os.makedirs(a.res, exist_ok=True)
FP = dict(dense='fp16', hybrid='fp'); ARMS = dict(dense=['fp16', 'w4kv4', 'w4kv2', 'knap5.155', 'grid5.155'], hybrid=['fp', 'w4kv4', 'w4kv2pace'])
rng = np.random.default_rng(91092)
items = {}
for m in ('dense', 'hybrid'):
    p = f'/SSD/actquant_rloop/E-0091/items/{a.items}_{m}.json'
    if os.path.exists(p):
        for x in json.load(open(p)): items[(m, x['id'])] = x


def loop(g, w=20, k=3):
    t = g[-400:]
    if len(t) < w * k: return False
    return max(collections.Counter(tuple(t[i:i + w]) for i in range(0, len(t) - w + 1)).values()) >= k


def ftype(r, s, it):
    if r['hit_cap']:
        base = 'capped_loop' if loop(r['gen_ids']) else 'capped'
        return base + ('_solved' if s['value'] == 1 else '')
    if not r['text'].strip(): return 'empty'
    if it['task'] == 'html_2k':
        if s['extraction'] == 0: return 'parse_fail'
        if s['value'] == 1: return 'perfect'
        if s['precision'] == 1: return 'missing_rows'
        if s['recall'] == 1: return 'extra_rows'
        return 'wrong_rows'
    if s.get('guarded'): return 'unsafe_solution_text'
    if s['value'] == 1: return 'correct_trace' if s['has_trace'] else 'correct_no_trace'
    if s['extraction'] == 0: return 'no_solution'
    return 'wrong_trace' if s['has_trace'] else 'wrong_no_trace'


rows = []
for fn in sorted(glob.glob(f'{a.raw}/*/*.jsonl')):
    if fn.endswith('timing.jsonl'): continue
    seen = set()
    for l in open(fn):
        r = json.loads(l)
        if r['id'] in seen: continue
        seen.add(r['id']); rows.append(r)
pu = open(f'{a.res}/per_unit.jsonl', 'w'); ou = open(f'{a.res}/outputs.jsonl', 'w'); D = {}
for r in rows:
    it = items[(r['model'], r['id'])]; s = S.score(it, r['text']); ft = ftype(r, s, it)
    split = 'smoke' if it['phase'] == 'smoke' else ('pilot' if it['order'] < 8 else 'main')
    by = dict(model=r['model'], cell=it['cell']); g = f"{r['model']}:{r['arm']}"
    for met, v in (('score', s['value']), ('finish', float(not r['hit_cap'])), ('tokens', r['n_tokens'])):
        pu.write(json.dumps(dict(metric=met, group=g, unit=r['id'], value=v, split=split, by=by)) + '\n')
    mg = np.array(r['margins'], dtype=float); lp = np.array(r['lps'], dtype=float)
    nnan = int(np.isnan(lp).sum()) if len(lp) else 0
    if nnan: ft = 'nan_logits'                         # engine85 NaN rows (E-0093): flagged, never scored silently as model output
    o = dict(model=r['model'], arm=r['arm'], cell=it['cell'], task=it['task'], id=r['id'], split=split, website=it.get('website'), score=s, type=ft, n_tokens=r['n_tokens'],
             gold_tok=it['gold_tok'], cap=r['cap'], hit_cap=r['hit_cap'], prompt_len=r['prompt_len'], first_margin=r.get('first_margin'),
             margin_mean=float(mg.mean()) if len(mg) else None, margin_min=float(mg.min()) if len(mg) else None, n_margin_lt1=int((mg < 1).sum()),
             lp_mean=float(np.nanmean(lp)) if len(lp) and nnan < len(lp) else None, n_nan_lp=nnan, text=r['text'] if len(r['text']) < 6000 else r['text'][:3000] + ' [...] ' + r['text'][-2500:])
    ou.write(json.dumps(o) + '\n'); D[(r['model'], r['arm'], r['id'])] = o
pu.close(); ou.close()


def boot(d, cl):
    """Paired mean and 95% bootstrap interval; resampling clusters cl (website for A, item for B)."""
    d = np.asarray(d, float); cl = np.asarray(cl); u = sorted(set(cl)); idx = [np.where(cl == c)[0] for c in u]
    if len(u) < 2: return float(d.mean()), [None, None]
    b = []
    for _ in range(a.boot):
        pick = rng.integers(0, len(u), len(u)); ii = np.concatenate([idx[p] for p in pick]); b.append(d[ii].mean())
    return float(d.mean()), [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


M = {}; T_ = ['## Per model x cell x arm x split\n',
              '| model | cell | arm | split | n | score | finish | tok mean | tok med | cell-specific | failure types |', '|---|---|---|---|---|---|---|---|---|---|---|']
f3 = lambda v: 'NA' if v is None else f'{v:.3f}'
for m in ('dense', 'hybrid'):
    for cell in ('A', 'B'):
        for arm in ARMS[m]:
            for split in ('smoke', 'pilot', 'main'):
                os_ = [o for (mm, aa, _), o in D.items() if mm == m and aa == arm and o['cell'] == cell and o['split'] == split]
                if not os_: continue
                sc = np.array([o['score']['value'] for o in os_]); tk = np.array([o['n_tokens'] for o in os_]); fin = 1 - np.mean([o['hit_cap'] for o in os_])
                ty = dict(collections.Counter(o['type'] for o in os_)); e = dict(n=len(os_), score=float(sc.mean()), finish=float(fin), tok_mean=float(tk.mean()), tok_med=float(np.median(tk)), types=ty)
                if cell == 'A':
                    h1 = [o['score']['halves']['first'] for o in os_]; h2 = [o['score']['halves']['second'] for o in os_ if o['score']['halves']['second'] is not None]
                    e.update(precision=float(np.mean([o['score']['precision'] for o in os_])), recall=float(np.mean([o['score']['recall'] for o in os_])),
                             first_half=float(np.mean(h1)), second_half=float(np.mean(h2)) if h2 else None)
                    cs = f"P {e['precision']:.3f} R {e['recall']:.3f} R1st {e['first_half']:.3f} R2nd {f3(e['second_half'])}"
                else:
                    pa = [o['score']['partial'] for o in os_ if o['score'].get('partial') is not None]; ratio = [o['n_tokens'] / o['gold_tok'] for o in os_]
                    e.update(partial=float(np.mean(pa)) if pa else None, len_ratio_med=float(np.median(ratio)),
                             outcome=dict(correct_trace=sum(o['type'] == 'correct_trace' for o in os_), correct_no_trace=sum(o['type'] == 'correct_no_trace' for o in os_),
                                          wrong_finished=sum((not o['hit_cap']) and o['score']['value'] == 0 for o in os_), capped=sum(o['hit_cap'] for o in os_)),
                             gold_over_cap=sum(o['gold_tok'] > o['cap'] for o in os_))
                    cs = f"partial {f3(e['partial'])} len/gold med {e['len_ratio_med']:.2f} {e['outcome']} gold>cap {e['gold_over_cap']}"
                M[f'{m}|{cell}|{arm}|{split}'] = e
                T_.append(f"| {m} | {cell} | {arm} | {split} | {e['n']} | {e['score']:.3f} | {e['finish']:.3f} | {e['tok_mean']:.0f} | {e['tok_med']:.0f} | {cs} | {ty} |")
T_ += ['\n## Paired FP - arm (main split only; 95% bootstrap: cell A by website, cell B by item)\n',
       '| model | cell | arm | n | clusters | FP score | arm score | gap | 95% | FP finish | arm finish | finish gap | 95% | median tokens arm/FP (B) |', '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
for m in ('dense', 'hybrid'):
    for cell in ('A', 'B'):
        order = []
        for arm in ARMS[m]:
            ids = sorted(i for (mm, aa, i), o in D.items() if mm == m and aa == arm and o['cell'] == cell and o['split'] == 'main' and (m, FP[m], i) in D)
            if not ids: continue
            fo = [D[(m, FP[m], i)] for i in ids]; ao = [D[(m, arm, i)] for i in ids]
            cl = [o['website'] if cell == 'A' else o['id'] for o in fo]
            order.append((float(np.mean([o['score']['value'] for o in ao])), arm))
            if arm == FP[m]: continue
            g, ci = boot([f['score']['value'] - x['score']['value'] for f, x in zip(fo, ao)], cl)
            gf, cif = boot([float(x['hit_cap']) - float(f['hit_cap']) for f, x in zip(fo, ao)], cl)
            rat = float(np.median([x['n_tokens'] / max(f['n_tokens'], 1) for f, x in zip(fo, ao)])) if cell == 'B' else None
            e = dict(n=len(ids), clusters=len(set(cl)), fp=float(np.mean([o['score']['value'] for o in fo])), arm=float(np.mean([o['score']['value'] for o in ao])), gap=g, ci=ci,
                     fp_finish=1 - float(np.mean([o['hit_cap'] for o in fo])), arm_finish=1 - float(np.mean([o['hit_cap'] for o in ao])), finish_gap=gf, finish_ci=cif, tok_ratio_med=rat)
            M[f'gap|{m}|{cell}|{arm}'] = e
            T_.append(f"| {m} | {cell} | {arm} | {e['n']} | {e['clusters']} | {e['fp']:.3f} | {e['arm']:.3f} | {g:+.3f} | [{f3(ci[0])}, {f3(ci[1])}] | {e['fp_finish']:.3f} | {e['arm_finish']:.3f} | "
                      f"{gf:+.3f} | [{f3(cif[0])}, {f3(cif[1])}] | {f3(rat)} |")
        if order:
            M[f'order|{m}|{cell}'] = [x for _, x in sorted(order, reverse=True)]
            T_.append(f"\nOrdering {m} cell {cell} (main, by score): " + ' > '.join(f'{x} {v:.3f}' for v, x in sorted(order, reverse=True)) + '\n')
T_.append('\n## Largest-loss examples (2 per model x cell x arm, main split: FP score - arm score, then longer output)\n')
for m in ('dense', 'hybrid'):
    for cell in ('A', 'B'):
        for arm in ARMS[m]:
            if arm == FP[m]: continue
            os_ = [o for (mm, aa, i), o in D.items() if mm == m and aa == arm and o['cell'] == cell and o['split'] != 'pilot' and (m, FP[m], i) in D]
            os_.sort(key=lambda o: (D[(m, FP[m], o['id'])]['score']['value'] - o['score']['value'], o['n_tokens']), reverse=True)
            for o in os_[:2]:
                f = D[(m, FP[m], o['id'])]
                T_.append(f"- **{m} {cell} {arm}** `{o['id']}` FP {f['score']['value']:.3f} ({f['type']}, {f['n_tokens']} tok, first margin {f['first_margin']}) vs arm {o['score']['value']:.3f} "
                          f"({o['type']}, {o['n_tokens']} tok, first margin {o['first_margin']}, mean margin {o['margin_mean']:.2f}, tokens with margin<1: {o['n_margin_lt1']})\n"
                          f"  - FP tail: `{f['text'][-200:]!r}`\n  - arm tail: `{o['text'][-200:]!r}`")
json.dump(dict(metrics=M, n_rows=len(rows)), open(f'{a.res}/metrics.json', 'w'), indent=1)
open(f'{a.res}/tables.md', 'w').write('\n'.join(T_) + '\n'); print(f'[finalize5] rows {len(rows)} -> {a.res}')
