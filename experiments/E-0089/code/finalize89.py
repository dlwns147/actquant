"""E-0089 scorer + tables (from E-0085 finalize85.py; MATH endpoint only).
  python code/finalize89.py <raw dir> <dest> [--n 200]      (cwd = search_tf5; exit 4 if an arm registered in results/picks/arms.json is short)
Arms and tiers: results/picks/arms.json {arm: {"tiers": [T_hi|T_mid|T_lo ..] ([] = reference only), "rule": .., "memory_bytes": ..}}; tier bytes from
results/picks/enum.json reading A (project formula, n = 16384), slack = tier - memory. An arm in several tiers is run once and reused.
Score: E-0074 mathscore.score_ids (credit needs the stop before the cap and </think>). Per budget x arm: accuracy, cap rate, tokens mean / median,
failure types, accuracy among items finished in every arm at that budget (post-treatment), per level / subject, paired differences vs fp16 and
vs the uniform arm of that budget (bootstrap 95% CI, exact two-sided sign test), seconds per item; for each non-uniform pick the components
with fewer bits than the uniform arm and whether the loss vs uniform is carried by cap failures or wrong answers."""
import argparse, collections, json, math, os, sys
import numpy as np
from finalize85 import paired, score
from hybridquant.eval import repeat_ratio
from transformers import AutoTokenizer


def sign_p(w, l):
    n = w + l
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(0, min(w, l) + 1)) / 2 ** n)


def lower_than(arch, ref):
    """components of arch with fewer bits than ref (W per linear; K / V bits; extra ThinK pruning)."""
    out = collections.Counter()
    for lin, bs in arch['q']['w'].items():
        for l, b in enumerate(bs):
            if b < ref['q']['w'][lin][l]: out[f'W {lin} {b}b'] += 1
    for tg in ('k', 'v'):
        for l, ((b, g), p) in enumerate(zip(arch['q'][tg], arch['p'][tg])):
            (rb, rg), rp = ref['q'][tg][l], ref['p'][tg][l]
            if b < rb: out[f'{tg.upper()} {b}b'] += 1
            if p > rp: out[f'{tg.upper()} prune{p}'] += 1
    return dict(out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('raw'); ap.add_argument('dest'); ap.add_argument('--n', type=int, default=200); a = ap.parse_args()
    E = os.environ['E89']; ARMS = json.load(open(f'{E}/results/picks/arms.json')); TB = {t: d['bytes'] for t, d in json.load(open(f'{E}/results/picks/enum.json'))['readings']['A_n16384']['tiers'].items()}; tok = AutoTokenizer.from_pretrained('/SSD/huggingface/Qwen/Qwen3-8B')
    R = {arm: {} for arm in ARMS}; short = []
    for arm in ARMS:
        fn = f'{a.raw}/{arm}_math.jsonl'
        for x in (json.loads(l) for l in open(fn)) if os.path.exists(fn) else ():
            s, ft, ans = score(x, tok); m = np.array(x['margins'])
            x.update(score=s, ftype=ft, answer=ans, rep=repeat_ratio(x['gen_ids']), margin_median=float(np.median(m)), low_margin_frac=float((m < .5).mean()),
                     mean_lp=float(np.mean(x['lps'])), ent_mean=float(np.mean(x['ents'])))
            R[arm][x['id']] = x
        if len(R[arm]) != a.n: short.append(f'{arm}: {len(R[arm])} of {a.n}')
    pu = open(f'{a.dest}/per_unit.jsonl', 'w'); ou = open(f'{a.dest}/outputs.jsonl', 'w')
    for arm, X in R.items():
        for i, x in X.items():
            by = dict(tiers='+'.join(ARMS[arm]['tiers']) or 'reference', rule=ARMS[arm]['rule'], level=x['level'], subject=x['subject'])
            for mt, v in (('acc', x['score']), ('cap', float(x['hit_cap'])), ('tokens', x['n_tokens'])): pu.write(json.dumps(dict(metric=mt, group=arm, unit=i, value=v, by=by)) + '\n')
            ou.write(json.dumps({k: x[k] for k in ('arm', 'id', 'level', 'subject', 'gold', 'score', 'ftype', 'answer', 'n_tokens', 'hit_cap', 'prompt_len', 'rep', 'margin_median',
                                                   'low_margin_frac', 'mean_lp', 'ent_mean', 'first_margin', 'sec_prefill', 'sec_decode', 'text')}) + '\n')
    pu.close(); ou.close()
    tim = [json.loads(l) for l in open(f'{a.raw}/timing.jsonl')] if os.path.exists(f'{a.raw}/timing.jsonl') else []
    mean = lambda v: float(np.mean(v)) if len(v) else float('nan'); md = []; metrics = {}; ex = []
    f = lambda p: '-' if p is None else f"{100 * p['diff']:+.1f} [{100 * p['lo']:+.1f}, {100 * p['hi']:+.1f}] {p['wins']}/{p['losses']} p={sign_p(p['wins'], p['losses']):.3f}"
    S = {arm: {i: x['score'] for i, x in X.items()} for arm, X in R.items()}
    for bud in ('T_hi', 'T_mid', 'T_lo'):
        arms = [arm for arm in ARMS if bud in ARMS[arm]['tiers'] and R[arm]]
        if not arms: continue
        uni = next((arm for arm in arms if ARMS[arm]['rule'].startswith('uniform')), None)
        fin = set.intersection(*[{i for i, x in R[arm].items() if not x['hit_cap']} for arm in arms + (['fp16'] if R.get('fp16') else [])])
        md += [f'\n## {bud} = {TB[bud] / 2**30:.4f} GiB (project formula, n = 16384, payload not measured peak; uniform arm {uni}; finished in every arm of this tier and fp16, post-treatment: n = {len(fin)})', '',
               '| arm | rule | memory GiB | slack MiB | n | acc | cap rate | tokens mean / median | acc finished-in-all | margin med | mean lp | vs fp16 [95%] w/l sign-p | vs uniform [95%] w/l sign-p | types | loops |', '|' + '---|' * 15]
        for arm in (['fp16'] if R.get('fp16') else []) + arms:
            X = list(R[arm].values()); c = dict(ARMS[arm]); tk = [x['n_tokens'] for x in X]
            if c.get('memory_bytes') is not None: c['slack_bytes'] = TB[bud] - c['memory_bytes']
            p0 = paired(S[arm], S['fp16']) if arm != 'fp16' and R.get('fp16') else None; pu_ = paired(S[arm], S[uni]) if uni and arm not in (uni, 'fp16') else None
            loss = None
            if pu_:
                cmn = set(R[arm]) & set(R[uni]); lost = [i for i in cmn if R[uni][i]['score'] > R[arm][i]['score']]
                loss = dict(lost=len(lost), by_type=dict(collections.Counter(R[arm][i]['ftype'] for i in lost)))
            rec = dict(tier=bud, rule=c['rule'], memory_bytes=c.get('memory_bytes'), slack_bytes=c.get('slack_bytes'), n=len(X), acc=mean([x['score'] for x in X]), cap_rate=mean([x['hit_cap'] for x in X]),
                       tokens_mean=mean(tk), tokens_median=float(np.median(tk)), acc_finished_all=mean([R[arm][i]['score'] for i in fin]), n_finished_all=len(fin), loops=sum(x['rep'] > .5 for x in X),
                       vs_fp16=p0, vs_uniform=pu_, loss_vs_uniform=loss, types=dict(collections.Counter(x['ftype'] for x in X)),
                       per_level={l: mean([x['score'] for x in X if x['level'] == l]) for l in sorted({x['level'] for x in X})},
                       per_subject={s: mean([x['score'] for x in X if x['subject'] == s]) for s in sorted({x['subject'] for x in X})},
                       lower_than_uniform=lower_than(c['arch'], ARMS[uni]['arch']) if c.get('arch') and uni and arm != uni and ARMS[uni].get('arch') else None)
            metrics[f'{bud}/{arm}'] = rec; gib = lambda v: '-' if v is None else f'{v / 2**30:.3f}'
            md.append(f"| {arm} | {c['rule']} | {gib(c.get('memory_bytes'))} | {'-' if c.get('slack_bytes') is None else f'{c["slack_bytes"] / 2**20:.1f}'} | {rec['n']} | {100 * rec['acc']:.1f} | {100 * rec['cap_rate']:.1f}% | {rec['tokens_mean']:.0f} / {rec['tokens_median']:.0f} | {100 * rec['acc_finished_all']:.1f} | {mean([x['margin_median'] for x in X]):.2f} | {mean([x['mean_lp'] for x in X]):.3f} | {f(p0)} | {f(pu_)} | {rec['types']} | {rec['loops']} |")
            ex.append(f'\n## {bud} / {arm}')
            for nm, ws in (('win', True), ('loss', False)):
                y = next((x for x in X if (x['score'] == 1) == ws), None)
                if y: ex.append(f"- **{nm}** {y['id']} ({y['level']}, {y['subject']}) · {y['ftype']} · {y['n_tokens']} tokens · median margin {y['margin_median']:.2f} · low-margin frac {y['low_margin_frac']:.3f} · mean lp {y['mean_lp']:.2f} · gold {str(y['gold'])[:80]!r} · answer {str(y['answer'])[:80]!r}\n  - tail: {y['text'][-300:]!r}")
        lv = sorted({l for arm in arms for l in metrics[f'{bud}/{arm}']['per_level']}); sj = sorted({s for arm in arms for s in metrics[f'{bud}/{arm}']['per_subject']})
        rows_ = (['fp16'] if R.get('fp16') else []) + arms
        md += ['', '| arm | ' + ' | '.join(lv) + ' |', '|' + '---|' * (len(lv) + 1)] + [f'| {arm} | ' + ' | '.join(f"{100 * metrics[f'{bud}/{arm}']['per_level'].get(l, float('nan')):.1f}" for l in lv) + ' |' for arm in rows_]
        md += ['', '| arm | ' + ' | '.join(sj) + ' |', '|' + '---|' * (len(sj) + 1)] + [f'| {arm} | ' + ' | '.join(f"{100 * metrics[f'{bud}/{arm}']['per_subject'].get(s, float('nan')):.0f}" for s in sj) + ' |' for arm in rows_]
        for arm in arms:
            r = metrics[f'{bud}/{arm}']
            if r['lower_than_uniform'] is not None or r['loss_vs_uniform']: md.append(f"- {arm}: fewer bits than uniform at {r['lower_than_uniform']}; items lost vs uniform {r['loss_vs_uniform']}")
    md += ['\n## Seconds per item (wall of the shard / items; batch in the row)', '', '| arm | shard | n | batch | s/item | peak GiB |', '|' + '---|' * 6] + [f"| {x['arm']} | {x.get('shard')} | {x['n']} | {x['B']} | {x['sec_per_item']:.1f} | {x['peak_gib']:.0f} |" for x in tim]
    open(f'{a.dest}/tables.md', 'w').write('\n'.join(md) + '\n'); open(f'{a.dest}/examples.md', 'w').write('\n'.join(ex) + '\n')
    json.dump(dict(metrics=metrics, short=short), open(f'{a.dest}/metrics.json', 'w'), indent=1); print('\n'.join(md)); print('SHORT:', short); sys.exit(4 if short else 0)
