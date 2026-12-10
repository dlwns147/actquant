"""E-0090 scorer + tables: python finalize90.py <raw> <dest> [--smoke]. Exit 4 if an arm is short (tables still written).
Scoring: E-0074 mathscore.score_ids via E-0087 finalize87.score (stop before the cap and </think> needed; capped runs score 0).
finish = ftype in {correct, wrong_answer} (thinking closed and a boxed answer); accuracy given finish is post-treatment (labelled).
Payload: E-0084 finalize84 formula (KIVI groups of 32, fp16 scale + zero per group, last 32 tokens BF16) per full-attention layer
at S = longest prompt of the items + 32768, batch 1; K and V halves counted with their own bits; prog = max(KV4(p+s), KV2(p+L)).
Phase-B arms and tiers come from results/picks/picks.json when it exists ({arm: {k, v, prog, tier}}, tiers {name: KiB/token})."""
import argparse, collections, json, math, os, sys
import numpy as np
sys.path.insert(0, '/SSD/actquant_rloop/work/rloop/experiments/E-0087/code')
from finalize87 import score
from scipy.stats import binomtest
CAP, HALF, N = 32768, 16384, 200
NB = 150   # common paired item count (first NB of the frozen order) fixed before any phase-B accuracy (report.md, cost rule)
KV_G = KV_R = 32
REF = ['fp', 'kv4', 'kv3', 'kv2']


def geom():
    c = json.load(open(os.environ['M4B'] + '/config.json')); c = c.get('text_config', c)
    return dict(kv_heads=c['num_key_value_heads'], head_dim=c['head_dim'], att=[i for i, t in enumerate(c['layer_types']) if t == 'full_attention'])


def half_bytes(bits, S, g):  # one of K / V of one layer, E-0084 layer_bytes / 2
    per = g['kv_heads'] * g['head_dim']; nq = ((S - KV_R) // KV_G) * KV_G if S > KV_R else 0
    return per * (S * 2 if bits >= 16 else nq * (bits / 8 + 4 / KV_G) + (S - nq) * 2)


def payload(cfg, p, g, L=CAP):
    """KV payload bytes of one sequence at its peak (batch 1), prompt reservation p, L generated tokens."""
    S = p + L
    if cfg.get('kv') == 'bf16': return sum(2 * half_bytes(16, S, g) for _ in g['att'])
    kv = lambda k, v, S: sum(half_bytes(int(k[str(i)] if str(i) in k else k[i]), S, g) + half_bytes(int(v[str(i)] if str(i) in v else v[i]), S, g) for i in g['att'])
    if cfg.get('prog'):
        s = cfg['prog']['s']; u4 = {i: 4 for i in g['att']}; u2 = {i: 2 for i in g['att']}
        return max(kv(u4, u4, p + s), kv(u2, u2, S))
    return kv(cfg['k'], cfg['v'], S)


def paired(a, b, alpha=.05, boot=10000):
    k = sorted(set(a) & set(b))
    if not k: return None
    d = np.array([a[x] - b[x] for x in k], float); bs = d[np.random.default_rng(0).integers(0, len(d), (boot, len(d)))].mean(1)
    w, l = int((d > 0).sum()), int((d < 0).sum())
    return dict(n=len(k), diff=float(d.mean()), lo=float(np.quantile(bs, alpha / 2)), hi=float(np.quantile(bs, 1 - alpha / 2)), alpha=alpha, a_only=w, b_only=l,
                sign_p=float(binomtest(w, w + l).pvalue) if w + l else 1.0)


def short_chk(CF, need, nb):
    return [f'{x}: {len(d)} of {need if x in REF else nb} (all rows)' for x, d in CF.items() if len(d) != (need if x in REF else nb)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('raw'); ap.add_argument('dest'); ap.add_argument('--smoke', action='store_true'); a = ap.parse_args()
    from transformers import AutoTokenizer
    from hybridquant.eval import repeat_ratio
    tok = AutoTokenizer.from_pretrained(os.environ['M4B']); g = geom(); E = os.environ['E90']
    its = json.load(open(f"{E}/results/items/{'smoke' if a.smoke else 'items'}.json")); need = len(its)
    p_res = max(len(tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True)).input_ids) for x in its)   # prompt reservation p
    picks = json.load(open(f'{E}/results/picks/picks.json')) if os.path.exists(f'{E}/results/picks/picks.json') else dict(arms={}, tiers={})
    C, wall, info, short = collections.defaultdict(dict), collections.defaultdict(float), {}, []
    for fn in sorted(os.listdir(a.raw)):
        q = f'{a.raw}/{fn}'; arm = fn.rsplit('_s', 1)[0]
        if fn.endswith('.info.json'): i = json.load(open(q)); wall[arm] += i['wall_s']; info.setdefault(arm, i)
        elif fn.endswith('.jsonl'):
            for l in open(q):
                x = json.loads(l); r, h = score(x, CAP, tok), score(x, HALF, tok); m = np.array(x['margins'])
                x.update(acc=int(r['correct']), ftype=r['ftype'], answer=r['answer'], cap_hit=int(r['hit_cap']), acc16=int(h['correct']), cap16=int(h['hit_cap']), finish=int(r['ftype'] in ('correct', 'wrong_answer')),
                         rep=float(repeat_ratio(x['gen_ids'])), margin_median=float(np.median(m)), low_margin_frac=float((m < .5).mean()), ent_mean=float(np.mean(x['ents'])), lp_mean=float(np.mean(x['lps'])),
                         gold_in_think=bool(r.get('gold_boxed_in_think')))
                C[arm][x['id']] = x
    if not C: sys.exit('no rows')
    CF = {x: dict(d) for x, d in C.items()}           # all rows (phase-A arms: 200 items)
    if not a.smoke:
        keep = {z['id'] for z in its[:NB]}
        for x in short_chk(CF, need, NB): short.append(x)
        C = collections.defaultdict(dict, {x: {i: z for i, z in d.items() if i in keep} for x, d in C.items()})
        need = NB
    arms = [x for x in REF if x in C] + sorted(x for x in C if x not in REF)
    cfgs = {x: (dict(kv='bf16') if x == 'fp' else info[x]['kvcfg']) for x in arms}
    pay = {x: payload(cfgs[x], p_res, g) / (p_res + CAP) / 1024 for x in arms}         # KiB per token at the peak length
    tiers = dict(picks.get('tiers') or {})          # picks90 values (p of the 200 items); recomputed from this run's uniform arms when present
    if 'kv3' in pay and 'kv2' in pay: tiers.update({'T_3': pay['kv3'], 'T_2.5': (pay['kv3'] + pay['kv2']) / 2})
    with open(a.dest + '/per_unit.jsonl', 'w') as pu, open(a.dest + '/outputs.jsonl', 'w') as ou:
        for arm in arms:
            if len(C[arm]) != need: short.append(f'{arm}: {len(C[arm])} of {need} (common set)')
            for x in C[arm].values():
                by = dict(level=x['level'], subject=x['subject'])
                for mt, k in (('acc', 'acc'), ('acc16k', 'acc16'), ('finish', 'finish'), ('cap32k', 'cap_hit'), ('cap16k', 'cap16'), ('tokens', 'n_tokens')):
                    pu.write(json.dumps(dict(metric=mt, group=arm, unit=x['id'], value=x[k], by=by)) + '\n')
                ou.write(json.dumps(dict({k: x[k] for k in ('arm', 'id', 'level', 'subject', 'gold', 'answer', 'acc', 'ftype', 'finish', 'acc16', 'cap_hit', 'cap16', 'n_tokens', 'prompt_len', 'rep', 'margin_median', 'low_margin_frac', 'ent_mean', 'lp_mean', 'gold_in_think')},
                                     text_head=x['text'][:300], text_tail=x['text'][-1200:], raw=a.raw)) + '\n')
    mean = lambda v: float(np.mean(v)) if len(v) else float('nan'); pct = lambda v: f'{100 * v:.1f}'
    f = lambda d: '-' if d is None else f"{100 * d['diff']:+.1f} [{100 * d['lo']:+.1f}, {100 * d['hi']:+.1f}] {d['a_only']}/{d['b_only']} p={d['sign_p']:.3g}"
    L = [f'Memory = KV payload by E-0084\'s formula at batch 1, peak length {p_res} (longest prompt) + {CAP}; weights (W4 AWQ-only) and state (PACE48) equal across quantized arms; payload-controlled, NOT a measured peak.', '',
         '## Arms', '', '| arm | K bits per full-attn layer | V bits | prog | KV KiB/token | tier | slack vs tier (KiB/token) |', '|' + '---|' * 7]
    for x in arms:
        c = cfgs[x]; t = (picks['arms'].get(x) or {}).get('tier')
        L.append(f"| {x} | {c.get('k', 'bf16')} | {c.get('v', 'bf16')} | {c.get('prog')} | {pay[x]:.2f} | {t or '-'} | {'-' if not t else f'{tiers[t] - pay[x]:+.3f}'} |")
    L += ['', 'Tiers (KiB/token): ' + ', '.join(f'{k} = {v:.3f}' for k, v in tiers.items()), '',
          '## Main table (cap 32K; capped runs score 0)', '', '| arm | n | acc | acc at 16K | finish rate | acc given finish (post-treatment) | cap rate 16K | cap rate 32K | tokens mean / median | s/item | failure types | loops (repeat > .5) | margin median | margin < .5 | entropy | logp sampled |', '|' + '---|' * 16]
    met = {}
    for x in arms:
        Z = list(C[x].values()); fin = [z for z in Z if z['finish']]; r = lambda k: mean([z[k] for z in Z])
        met[x] = dict(n=len(Z), acc=r('acc'), acc16=r('acc16'), finish=r('finish'), acc_given_finish=mean([z['acc'] for z in fin]), cap16=r('cap16'), cap32=r('cap_hit'), tokens_mean=r('n_tokens'), tokens_median=float(np.median([z['n_tokens'] for z in Z])),
                      sec_per_item=wall[x] / max(1, len(Z)), types=dict(collections.Counter(z['ftype'] for z in Z)), loops=sum(z['rep'] > .5 for z in Z), kv_kib_per_token=pay[x], cfg=cfgs[x])
        m = met[x]
        L.append(f"| {x} | {len(Z)} | {pct(m['acc'])} | {pct(m['acc16'])} | {pct(m['finish'])} | {pct(m['acc_given_finish'])} ({len(fin)}) | {pct(m['cap16'])}% | {pct(m['cap32'])}% | {m['tokens_mean']:.0f} / {m['tokens_median']:.0f} | {m['sec_per_item']:.0f} | {m['types']} | {m['loops']} | {r('margin_median'):.2f} | {r('low_margin_frac'):.3f} | {r('ent_mean'):.3f} | {r('lp_mean'):.3f} |")
    L += ['', '## Paired differences (row - column, points; bootstrap 95%; row-only / column-only; two-sided sign test)', '', '| arm | metric | vs fp | vs kv3 | vs kv2 |', '|---|---|---|---|---|']
    acc = {x: {i: z['acc'] for i, z in C[x].items()} for x in arms}; fz = {x: {i: z['finish'] for i, z in C[x].items()} for x in arms}
    PD = {}
    for x in arms:
        for mt, D in (('acc', acc), ('finish', fz)):
            row = [paired(D[x], D[o]) if o in D and o != x else None for o in ('fp', 'kv3', 'kv2')]; PD[f'{x}/{mt}'] = row; L.append(f'| {x} | {mt} | ' + ' | '.join(map(f, row)) + ' |')
    L += ['', '## Per level (acc / finish / cap 32K / median tokens)', '', '| level | ' + ' | '.join(arms) + ' |', '|' + '---|' * (len(arms) + 1)]
    for lv in sorted({z['level'] for x in arms for z in C[x].values()}):
        cell = lambda Z: f"{pct(mean([z['acc'] for z in Z]))} / {pct(mean([z['finish'] for z in Z]))} / {pct(mean([z['cap_hit'] for z in Z]))}% / {np.median([z['n_tokens'] for z in Z]):.0f} (n {len(Z)})" if Z else '-'
        L.append(f'| {lv} | ' + ' | '.join(cell([z for z in C[x].values() if z['level'] == lv]) for x in arms) + ' |')
    L += ['', '## Per subject (acc)', '', '| subject | ' + ' | '.join(arms) + ' |', '|' + '---|' * (len(arms) + 1)]
    for sj in sorted({z['subject'] for x in arms for z in C[x].values()}):
        L.append(f'| {sj} | ' + ' | '.join((lambda Z: f"{pct(mean([z['acc'] for z in Z]))} (n {len(Z)})" if Z else '-')([z for z in C[x].values() if z['subject'] == sj]) for x in arms) + ' |')
    # Use rule (phase B): per tier, each phase-B arm vs every arm at or under that tier; Bonferroni per tier (family .05)
    use = {}
    for t, T in tiers.items():
        B = [x for x in arms if (picks['arms'].get(x) or {}).get('tier') == t]; others = [o for o in arms if o != 'fp' and pay[o] <= T * (1 + 1e-9)]
        pairs = [(x, o) for x in B for o in others if o != x and not (o in B and arms.index(o) < arms.index(x))]   # each unordered pair once
        if not pairs: continue
        al = .05 / len(pairs); use[t] = []
        L += ['', f'## Use rule, tier {t} ({T:.3f} KiB/token): {len(pairs)} comparisons, Bonferroni alpha {al:.4f}', '', '| arm | vs | diff [CI] | beats (>= 5 pt, CI excludes 0) | holds (lower bound > -5 pt) |', '|---|---|---|---|---|']
        for x, o in pairs:
            d = paired(acc[x], acc[o], alpha=al); use[t].append(dict(arm=x, vs=o, **d))
            L.append(f"| {x} | {o} | {f(d)} | {d['diff'] >= .05 and d['lo'] > 0} | {d['lo'] > -.05} |")
    if not a.smoke:
        RA = [x for x in REF if x in CF]
        L += ['', f'## Phase A on all {N} items (separate from the common {NB}; acc / finish / cap 32K / tokens median)', '', '| arm | n | acc | finish | cap 32K | tokens median | acc vs fp | acc vs kv2 |', '|' + '---|' * 8]
        A2 = {x: {i: z['acc'] for i, z in CF[x].items()} for x in RA}
        for x in RA:
            Z = list(CF[x].values()); L.append(f"| {x} | {len(Z)} | {pct(mean([z['acc'] for z in Z]))} | {pct(mean([z['finish'] for z in Z]))} | {pct(mean([z['cap_hit'] for z in Z]))}% | {np.median([z['n_tokens'] for z in Z]):.0f} | " + ' | '.join(f(paired(A2[x], A2[o]) if o in A2 and o != x else None) for o in ('fp', 'kv2')) + ' |')
        with open(a.dest + '/per_unit_A200.jsonl', 'w') as pu:
            for x in RA:
                for z in CF[x].values():
                    for mt, k in (('acc', 'acc'), ('finish', 'finish'), ('cap32k', 'cap_hit'), ('tokens', 'n_tokens')): pu.write(json.dumps(dict(metric=mt, group=x, unit=z['id'], value=z[k], by=dict(level=z['level'], subject=z['subject']))) + '\n')
    ex = []
    for x in arms:
        for nm, sel in (('win', lambda z: z['acc'] == 1), ('loss (capped)', lambda z: z['cap_hit'] == 1), ('loss (wrong)', lambda z: z['ftype'] == 'wrong_answer')):
            y = next((z for z in C[x].values() if sel(z)), None)
            if y: ex.append(f"- **{x} {nm}** {y['id']} ({y['level']}) · {y['ftype']} · answer {y['answer']!r} · gold {y['gold']!r} · {y['n_tokens']} tokens · median margin {y['margin_median']:.2f} · margin<.5 {y['low_margin_frac']:.3f} · mean lp {y['lp_mean']:.2f} · repeat {y['rep']:.2f}\n  - tail: {y['text'][-300:]!r}")
    L += ['', f'SHORT: {short}']
    open(a.dest + '/tables.md', 'w').write('\n'.join(L) + '\n'); open(a.dest + '/examples.md', 'w').write('\n'.join(ex) + '\n')
    json.dump(dict(metrics=met, paired=PD, tiers=tiers, use=use, prompt_reservation=p_res, short=short), open(a.dest + '/metrics.json', 'w'), indent=1)
    print('\n'.join(L)); sys.exit(4 if short else 0)


if __name__ == '__main__': main()
