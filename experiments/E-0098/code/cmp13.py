"""E-0098 exec_13 summaries (CPU; run in the tf5 container after `source code/env.sh`, needs the tokenizer for math8k).
  python cmp13.py acc   <acc_dir>                        -> <acc_dir>/acceptance13.json (acc13 new_<case>.json per case, known-oracle logs)
  python cmp13.py math8k <dir> <case> <new.jsonl> <ref.jsonl> [cap=8192]
                                                         -> <dir>/math8k_<case>.json: paired accuracy engine98i vs engine98g on the same
                                                            items (ref rows may be 32K-cap engine98g rows: scored at `cap` by
                                                            mathscore.score_ids, which equals an 8K-cap run because engine98g is
                                                            batch-invariant and its Tmax is the same); per level / subject, failure
                                                            types, token counts, first differing token
  python cmp13.py proj  <prof_dir> <out.json>            -> 400-item 32K wall projection per row type (see proj())"""
import json, os, sys, glob, math, random


def acc(d):
    out = {}
    for f in sorted(glob.glob(f'{d}/new_*.json')):
        r = json.load(open(f)); c = r['case']
        out[c] = dict(conf=r.get('conf'), gdn98f=r.get('gdn98f_stats'),
                      runs={k: dict(agg=v['agg'], sec=v['info']['sec'], tiers=v['info']['tiers'], moves=v['info']['moves'], step_ms=v['info']['step_ms'],
                                    graph=v['info']['graph'], first_disagree={i: p.get('first_disagree') for i, p in v['items'].items()},
                                    ref_margin_at_disagree={i: p.get('ref_margin_at_disagree') for i, p in v['items'].items() if p.get('n_disagree')})
                            for k, v in r['runs'].items()},
                      B8_vs_mix=dict(max_abs=max([x['max_abs'] for x in r['B8_vs_mix'].values()] or [None]),
                                     mean_abs=sum(x['mean_abs'] * x['n'] for x in r['B8_vs_mix'].values()) / max(1, sum(x['n'] for x in r['B8_vs_mix'].values())),
                                     bitwise_items=sum(x['bitwise'] for x in r['B8_vs_mix'].values())))
    for f in sorted(glob.glob(f'{d}/known/*.json')):
        k = json.load(open(f)); c = k.get('case')
        out.setdefault(c, {})['known'] = {i: (v.get('kv') or v.get('state_mismatch')) for i, v in k.get('items', {}).items()}
    json.dump(out, open(f'{d}/acceptance13.json', 'w'), indent=1)
    for c, v in out.items():
        for k, x in v.get('runs', {}).items():
            print(c, k, json.dumps(x['agg']), 'tiers', x['tiers'], 'step_ms', x['step_ms'])
        print(c, 'B8_vs_mix', json.dumps(v.get('B8_vs_mix')), 'known', json.dumps(v.get('known'))[:300])


def math8k(d, case, fnew, fref, cap=8192):
    import mathscore as M
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.environ['M4B'])
    dec = lambda ids: tok.decode(ids, skip_special_tokens=False)
    rd = lambda f: {json.loads(l)['id']: json.loads(l) for l in open(f)}
    N, R = rd(fnew), rd(fref); ids = [i for i in N if i in R]
    rows = []
    for i in ids:
        a, b = N[i], R[i]
        sa, sb = M.score_ids(a['gen_ids'], a['gold'], cap, dec), M.score_ids(b['gen_ids'], b['gold'], cap, dec)
        fd = next((k for k, (x, y) in enumerate(zip(a['gen_ids'][:cap], b['gen_ids'][:cap])) if x != y), None)
        rows.append(dict(id=i, level=a.get('level'), subject=a.get('subject'), new=int(sa['correct']), ref=int(sb['correct']), ftype_new=sa['ftype'], ftype_ref=sb['ftype'],
                         n_new=sa['n_tokens'], n_ref=sb['n_tokens'], first_diff=fd, ans_new=sa['answer'], ans_ref=sb['answer']))
    n = len(rows); dif = [r['new'] - r['ref'] for r in rows]; m = sum(dif) / max(1, n)
    rng = random.Random(0); bs = sorted(sum(rng.choice(dif) for _ in range(n)) / n for _ in range(10000))
    b01 = sum(1 for r in rows if r['new'] > r['ref']); b10 = sum(1 for r in rows if r['new'] < r['ref'])
    def brk(key):
        o = {}
        for r in rows: g = o.setdefault(str(r[key]), dict(n=0, new=0, ref=0)); g['n'] += 1; g['new'] += r['new']; g['ref'] += r['ref']
        return o
    ft = {}
    for r in rows:
        for w in ('new', 'ref'): ft.setdefault(w, {}).setdefault(r['ftype_' + w], 0); ft[w][r['ftype_' + w]] += 1
    res = dict(case=case, cap=cap, n=n, acc_new=sum(r['new'] for r in rows) / max(1, n), acc_ref=sum(r['ref'] for r in rows) / max(1, n), diff=m,
               ci95=[bs[249], bs[9749]], new_only=b01, ref_only=b10, identical_tokens=sum(1 for r in rows if r['first_diff'] is None and r['n_new'] == r['n_ref']),
               mean_tokens_new=sum(r['n_new'] for r in rows) / max(1, n), mean_tokens_ref=sum(r['n_ref'] for r in rows) / max(1, n),
               by_level=brk('level'), by_subject=brk('subject'), ftypes=ft, rows=rows)
    json.dump(res, open(f'{d}/math8k_{case}.json', 'w'), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != 'rows'}))


# ------------------------------------------------------------------------------------------------ projection
def _tier(n, MF, tiers):
    t = MF
    for x in tiers:
        if x >= n: t = x
    return t


def simulate(lens, prompts, B, MF, tiers, ms_fn):
    """engine98f / engine98i scheduling on known token counts: returns (seconds, {m: forwards}). ms_fn(m, mean ctx) -> ms per step
    (GPU step + host + sampler). tiers = None: always MF rows (engine98g)."""
    nsl = (B + MF - 1) // MF; caps = [min(MF, B - k * MF) for k in range(nsl)]
    q = list(zip(lens, prompts)); S = [[None] * MF for _ in range(nsl)]; t = 0.0; cnt = {}
    def admit(k, r):
        n, p = q.pop(0)
        S[k][r] = [n - 1, p + 1] if n > 1 else None
    for k in range(nsl):
        for r in range(caps[k]):
            if q: admit(k, r)
    while any(x is not None for sl in S for x in sl):
        for k in range(nsl):
            live = [r for r in range(MF) if S[k][r] is not None]
            if not live: continue
            if tiers and not q:
                m = _tier(len(live), MF, tiers)
                hi = [r for r in live if r >= m]; free = [r for r in range(m) if S[k][r] is None]
                for r, r2 in zip(hi, free): S[k][r2] = S[k][r]; S[k][r] = None
                live = [r for r in range(MF) if S[k][r] is not None]
            m = _tier(max(live) + 1, MF, tiers) if tiers else MF
            ctx = sum(S[k][r][1] for r in live) / len(live)
            t += ms_fn(m, ctx) / 1e3; cnt[m] = cnt.get(m, 0) + 1
            for r in live:
                x = S[k][r]; x[0] -= 1; x[1] += 1
                if x[0] <= 0: S[k][r] = None
            for r in range(caps[k]):
                if S[k][r] is None and q: admit(k, r)
        if not q and nsl > 1:
            for kb in range(nsl - 1, 0, -1):
                rows = [r for r in range(MF) if S[kb][r] is not None]
                if not rows: continue
                free = [(k, r) for k in range(kb) for r in range(MF) if S[k][r] is None]
                if len(free) < len(rows): break
                for r, (k2, r2) in zip(rows, free): S[k2][r2] = S[kb][r]; S[kb][r] = None
    return t, cnt


def _model(profs):
    """per tier m: ms(ctx) = a + b * ctx from prof13 files at two L0 (step + host + sampler)."""
    pts = {}
    for p in profs:
        sm = {int(k): x for k, x in (p.get('sampler_ms') or {}).items()}
        for live, v in p['tiers'].items():
            smp = sm.get(v['m'], 0.0) or 0.0
            if int(live) != v['m'] and not (v['m'] == p['MF'] and int(live) >= p['MF']): continue      # phases where the tier is full
            ctx = p['L0'] + p['phase'] * (list(p['tiers']).index(live) + 0.5)
            pts.setdefault(v['m'], []).append((ctx, v['step_ms'] + (v['host_ms'] or 0) + smp))
    fit = {}
    for m, v in pts.items():
        v.sort()
        if len(v) >= 2 and v[-1][0] > v[0][0]:
            b = (v[-1][1] - v[0][1]) / (v[-1][0] - v[0][0]); a = v[0][1] - b * v[0][0]
        else: a, b = v[0][1], 0.0
        fit[m] = (a, b)
    def fn(m, ctx):
        if m not in fit: m = min(fit, key=lambda x: (x < m, abs(x - m)))
        a, b = fit[m]; return a + b * ctx
    return fn, fit


SRC = dict(U2='K2', U3='K', U4='R', Sb='Sb', S3='S', S2='S5', A3='R')        # E-0100 engine98g rows giving the 32K token counts per row type


def proj(pdir, outf, raw=None):
    raw = raw or os.environ.get('RAW98G', '/SSD/actquant_rloop/E-0100/raw98g')
    res = {}
    for case, src in SRC.items():
        pr = [json.load(open(f)) for f in glob.glob(f'{pdir}/prof_ref_{case}_MF128_L*.json')]
        pn = {}
        for f in glob.glob(f'{pdir}/prof_new_{case}_MF*_L*.json'):
            p = json.load(open(f)); pn.setdefault(p['MF'], []).append(p)
        if not pr or not pn: continue
        fg, fitg = _model(pr); r = dict(src=src, sets={}, fit_ref=fitg)
        for st in ('e90', 'new200'):
            f = f'{raw}/{src}_{st}.jsonl'; tf = f'{raw}/timing_{src}_{st}.jsonl'
            if not os.path.exists(f): continue
            L = [json.loads(l) for l in open(f)]; lens = [x['n_tokens'] for x in L]; prm = [x['prompt_len'] for x in L]
            tim = json.loads(open(tf).readline()) if os.path.exists(tf) else {}
            B = tim.get('B', 128)
            sg, cg = simulate(lens, prm, B, 128, None, fg)
            e = dict(n=len(L), B=B, actual_g=tim.get('sec'), sim_g=sg, calls_g_actual=tim.get('calls'), calls_g_sim=sum(cg.values()), new={})
            for MF, ps in pn.items():
                fn, fit = _model(ps); tiers = [MF] + [t for t in (256, 128, 64, 32, 16, 8) if t < MF]
                Bn = max(MF, (B + MF - 1) // MF * MF) if MF > 128 else B
                sn, cn = simulate(lens, prm, Bn, MF, tiers, fn)
                e['new'][MF] = dict(B=Bn, sim=sn, forwards=cn, speedup_vs_sim_g=sg / sn, projected_wall=(tim.get('sec') or sg) * sn / sg)
            r['sets'][st] = e
        r['total_400'] = dict(actual_g=sum(e['actual_g'] or e['sim_g'] for e in r['sets'].values()),
                              new={MF: sum(e['new'][MF]['projected_wall'] for e in r['sets'].values() if MF in e['new']) for MF in pn})
        res[case] = r; print(case, json.dumps(r['total_400']), {st: (round(e['sim_g']), e['actual_g']) for st, e in r['sets'].items()}, flush=True)
    json.dump(res, open(outf, 'w'), indent=1, default=str)


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'acc': acc(a[1])
    elif a[0] == 'math8k': math8k(a[1], a[2], a[3], a[4], int(a[5]) if len(a) > 5 else 8192)
    elif a[0] == 'proj': proj(a[1], a[2])
