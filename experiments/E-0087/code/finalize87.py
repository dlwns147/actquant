"""E-0087 scorer + tables: python finalize87.py <raw> <dest> [--cap 32768 --half 16384 --smoke]. Exit 4 if a cell is short (tables still written).
Scoring: E-0074 score_ids (stop before the cap and </think> needed); gpqa: the last boxed letter after </think>, else the last 'answer is X'."""
import argparse, collections, json, math, os, re, sys
import numpy as np
BEN = ['math', 'gpqa', 'aime']; TH = dict(hybrid=(248069, 248046, 248044), dense=(151668, 151645, 151643)); NEED = dict(math=40, gpqa=40, aime=30)


def letter(t):
    import mathscore as M
    b = M.last_boxed(t)
    if b is not None:
        b = re.sub(r'\\(text|textbf|mathrm|mathbf)\b', '', b); m = re.match(r'[\s{(\[$]*([A-D])(?![A-Za-z])', b)
        if m: return m.group(1)
    m = re.findall(r'answer\s*(?:is|:)?\s*[*:\s({\\boxed]*\b([A-D])\b', t or '', re.I); return m[-1].upper() if m else None


def score(x, cap, tok):
    import mathscore as M
    M.THINK_END, M.IM_END, M.EOT = TH[x['model']]; dec = lambda t: tok.decode(t, skip_special_tokens=False); g = list(x['gen_ids'])
    if x['model'] == 'dense' and g[-1] == M.EOT: g[-1] = M.IM_END
    r = M.score_ids(g, x['gold'], cap, dec)
    if x['bench'] == 'gpqa' and r['stopped'] and r['think_closed']:
        b = r['ids'][:-1]; ans = letter(dec(b[b.index(M.THINK_END) + 1:]))
        r.update(answer=ans, ftype='no_letter' if ans is None else 'correct' if ans == x['gold'] else 'wrong_answer', correct=ans == x['gold'])
    return r


def paired(a, b, boot=10000):
    """mean(a - b) over common units; bootstrap 95% interval; sd; items for a 1.96 sd / sqrt(n) half-width of .05."""
    k = sorted(set(a) & set(b))
    if not k: return None
    d = np.array([a[x] - b[x] for x in k], float); bs = d[np.random.default_rng(0).integers(0, len(d), (boot, len(d)))].mean(1); sd = d.std(ddof=1) if len(d) > 1 else 0.
    use = sd or len(k) ** -.5      # no discordant pair: sd of one discordant pair in n, so the size is never 0
    return dict(n=len(k), diff=float(d.mean()), lo=float(np.quantile(bs, .025)), hi=float(np.quantile(bs, .975)), fp_only=int((d > 0).sum()), kv2_only=int((d < 0).sum()), sd=float(sd), sd_floor=bool(sd == 0), n_needed=int(math.ceil((1.96 * use / .05) ** 2 - 1e-9)))


def label(acc, cap, gpuh):
    """Prereg rule; CAPPED first, because a capped accuracy is not read as hard or easy."""
    return 'CAPPED' if cap > .15 else 'TOO EASY' if acc > .92 else 'TOO HARD' if acc < .30 else 'COSTLY' if gpuh > 5 else 'USE'


def main():
    p = argparse.ArgumentParser(); p.add_argument('raw'); p.add_argument('dest'); p.add_argument('--cap', type=int, default=32768); p.add_argument('--half', type=int, default=16384); p.add_argument('--smoke', action='store_true'); a = p.parse_args()
    from transformers import AutoTokenizer
    from hybridquant.eval import repeat_ratio
    T = dict(hybrid=AutoTokenizer.from_pretrained('/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B'), dense=AutoTokenizer.from_pretrained('/SSD/huggingface/Qwen/Qwen3-8B'))
    C = {}; wall = {}; short = []
    for md in TH:
        for arm in ('fp', 'kv2'):
            for b in BEN: C[md, b, arm] = {}
            for fn in sorted(os.listdir(a.raw)):
                q = f'{a.raw}/{fn}'
                if not fn.startswith(f'{md}_{arm}'): continue
                if fn.endswith('.timing.jsonl'): wall.setdefault((md, arm), []).append(sum(json.loads(l)['wall_s'] for l in open(q)))
                elif fn.endswith('.info.json'): i = json.load(open(q)); wall[md, arm, i['bench']] = i['wall_s']
                elif fn.endswith('.jsonl'):
                    for l in open(q):
                        x = json.loads(l); r, h = score(x, a.cap, T[md]), score(x, a.half, T[md]); m = np.array(x['margins'])
                        x.update(acc=int(r['correct']), ftype=r['ftype'], answer=r['answer'], cap_hit=int(r['hit_cap']), acc16=int(h['correct']), cap16=int(h['hit_cap']), n_tokens=r['n_tokens'], rep=float(repeat_ratio(x['gen_ids'])),
                                 margin_median=float(np.median(m)), low_margin_frac=float((m < .5).mean()), ent_mean=float(np.mean(x['ents'])), lp_mean=float(np.mean(x['lps']))); C[md, x['bench'], arm][x['id']] = x
    if not any(C.values()): sys.exit('no rows')
    with open(a.dest + '/per_unit.jsonl', 'w') as pu, open(a.dest + '/outputs.jsonl', 'w') as ou:
        for (md, b, arm), X in C.items():
            for x in X.values():
                by = dict(model=md, bench=b, cell=f'{md}/{b}', **({'level': x['level']} if x['level'] else {}))
                for mt, v in (('acc', x['acc']), ('acc16k', x['acc16']), ('cap', x['cap_hit']), ('cap16k', x['cap16']), ('tokens', x['n_tokens'])): pu.write(json.dumps(dict(metric=mt, group=arm, unit=f"{md}|{x['id']}", value=v, by=by)) + '\n')
                ou.write(json.dumps(dict({k: x[k] for k in ('model', 'arm', 'bench', 'id', 'level', 'subject', 'gold', 'answer', 'acc', 'ftype', 'acc16', 'cap_hit', 'cap16', 'n_tokens', 'prompt_len', 'rep', 'margin_median', 'low_margin_frac', 'ent_mean', 'lp_mean')}, text_head=x['text'][:300], text_tail=x['text'][-1200:], raw=a.raw)) + '\n')
    f = lambda d: '-' if d is None else f"{100 * d['diff']:+.1f} [{100 * d['lo']:+.1f}, {100 * d['hi']:+.1f}] {d['fp_only']}/{d['kv2_only']}"; mean = lambda v: float(np.mean(v)) if len(v) else float('nan')
    L = ['## Main table (cap 32K; gap = FP - KV2 in points, paired bootstrap 95%, FP only / KV2 only)', '', '| model | bench | n | FP acc | KV2 acc | gap at cap | gap at half cap | FP / KV2 cap rate 16K | FP / KV2 cap rate 32K | median tokens FP / KV2 | s/item FP / KV2 | items for +-5 pt | GPU-h per arm | label |', '|' + '---|' * 14]
    B2, lv, ex, met = [], [], [], {}
    for md in TH:
        for b in BEN:
            X, Y = C[md, b, 'fp'], C[md, b, 'kv2']; need = 2 if a.smoke else NEED[b]
            for arm, Z in (('fp', X), ('kv2', Y)):
                if len(Z) != need: short.append(f'{md}/{b}/{arm}: {len(Z)} of {need}')
            sec = {}
            for arm, Z in (('fp', X), ('kv2', Y)):
                tk = sum(x['n_tokens'] for x in Z.values()); allt = sum(x['n_tokens'] for bb in BEN for x in C[md, bb, arm].values())
                if (md, arm, b) in wall: sec[arm] = wall[md, arm, b] / max(1, len(Z))
                elif Z: w = sum(wall.get((md, arm), [])) or wall.get((md, arm, 'all')) or max([x.get('t_end', 0) for bb in BEN for x in C[md, bb, arm].values()]); sec[arm] = w * tk / allt / len(Z)
            if not X or not Y: L.append(f'| {md} | {b} | {len(X)}/{len(Y)} | incomplete |' + ' |' * 10); continue
            ids = sorted(set(X) & set(Y)); g = lambda Z, k: {i: Z[i][k] for i in ids}; P, H = paired(g(X, 'acc'), g(Y, 'acc')), paired(g(X, 'acc16'), g(Y, 'acc16'))
            r = lambda Z, k: mean([x[k] for x in Z.values()]); s = max(sec.values()); gh = P['n_needed'] * s / 3600; lb = label(r(X, 'acc'), r(X, 'cap_hit'), gh) if len(X) == need == len(Y) else 'incomplete'
            met[f'{md}/{b}'] = dict(n=len(ids), fp_acc=r(X, 'acc'), kv2_acc=r(Y, 'acc'), gap=P, gap16k=H, fp_acc16=r(X, 'acc16'), kv2_acc16=r(Y, 'acc16'), fp_cap16=r(X, 'cap16'), fp_cap32=r(X, 'cap_hit'), kv2_cap16=r(Y, 'cap16'), kv2_cap32=r(Y, 'cap_hit'), sec_per_item=sec, n_needed=P['n_needed'], gpu_h_per_arm=gh, label=lb,
                                    fp_types=dict(collections.Counter(x['ftype'] for x in X.values())), kv2_types=dict(collections.Counter(x['ftype'] for x in Y.values())))
            md_ = lambda Z: float(np.median([x['n_tokens'] for x in Z.values()]))
            L.append(f"| {md} | {b} | {len(ids)} | {100 * r(X, 'acc'):.1f} | {100 * r(Y, 'acc'):.1f} | {f(P)} | {f(H)} | {100 * r(X, 'cap16'):.0f}% / {100 * r(Y, 'cap16'):.0f}% | {100 * r(X, 'cap_hit'):.0f}% / {100 * r(Y, 'cap_hit'):.0f}% | {md_(X):.0f} / {md_(Y):.0f} | {sec['fp']:.0f} / {sec['kv2']:.0f} | {P['n_needed']} | {gh:.1f} | {lb} |")
            for arm, Z in (('fp', X), ('kv2', Y)):
                fin = [x for x in Z.values() if not x['cap_hit']]
                B2.append(f"| {md} | {b} | {arm} | {dict(collections.Counter(x['ftype'] for x in Z.values()))} | {sum(x['rep'] > .5 for x in Z.values())} | {len(fin)} / {100 * mean([x['acc'] for x in fin]):.1f} | {r(Z, 'margin_median'):.2f} | {r(Z, 'low_margin_frac'):.3f} | {r(Z, 'ent_mean'):.3f} | {r(Z, 'lp_mean'):.3f} |")
                if b == 'math':
                    for l in sorted({x['level'] for x in Z.values()}): q = [x for x in Z.values() if x['level'] == l]; lv.append(f"| {md} | {l} | {arm} | {len(q)} | {100 * mean([x['acc'] for x in q]):.1f} | {100 * mean([x['cap_hit'] for x in q]):.0f}% | {np.median([x['n_tokens'] for x in q]):.0f} |")
                for nm, w in (('win', 1), ('loss', 0)):
                    y = next((x for x in Z.values() if x['acc'] == w), None)
                    if y: ex.append(f"- **{md}/{b}/{arm} {nm}** {y['id']} · {y['ftype']} · answer {y['answer']!r} · gold {y['gold']!r} · {y['n_tokens']} tokens · median margin {y['margin_median']:.2f} · mean lp {y['lp_mean']:.2f} · repeat {y['rep']:.2f}\n  - tail: {y['text'][-300:]!r}")
    L += ['', '## Failure types, signals', '', '| model | bench | arm | types | loops (repeat > .5) | finished n / acc (post-treatment) | margin median | margin < .5 | entropy | logp of sampled token |', '|' + '---|' * 10] + B2 + ['', '## MATH by level', '', '| model | level | arm | n | acc | cap rate | median tokens |', '|' + '---|' * 7] + lv
    L += ['', 'Notes: s/item, hybrid = batch wall / items (an HF batch runs until its longest item ends); dense = engine wall x the benchmark\'s token share / items. GPU-h per arm = items needed x the slower arm\'s s/item; a pair of arms with no discordant item uses the sd of one discordant pair. Items exist: GPQA-Diamond 198, AIME 2024 30.', '', f'SHORT: {short}']
    open(a.dest + '/tables.md', 'w').write('\n'.join(L) + '\n'); open(a.dest + '/examples.md', 'w').write('\n'.join(ex) + '\n'); json.dump(dict(metrics=met, short=short), open(a.dest + '/metrics.json', 'w'), indent=1)
    print('\n'.join(L)); sys.exit(4 if short else 0)


if __name__ == '__main__': main()
