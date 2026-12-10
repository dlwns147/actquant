"""E-0093 step 12 acceptance of engine93sp3 (rule (a) + deferred mask + 3-bit bit planes) vs fake93k3 on knap7 / grid344.
From accept93sp2.py, with:
 - 8 test prompts: 3 single MATH-500 problems as they are (chat + suffix, <= 128 tokens: mask deferred to the decode step that
   feeds token 128), 1 of ~300 tokens, 4 > 512 tokens (consecutive problems joined, as step 11). Fillers of the B = 24 / 128
   queues: half single problems as they are (most <= 128 tokens), half 130-1500-token joined prompts (short and long rows mixed).
 - (a) storage: each test prompt prefilled in engine93sp3, then M = min(200, ntok) decode steps FORCED to the fake reference
   tokens at B = 1; the fake rule applied to the SAME raw K / V (recorded from the packed run) vs the packed storage (dequantized,
   un-rotated, scattered) over [0, ke) / [0, n + M - R); masks vs a fake93k3 run with the same forced tokens (storage_check doc). Prompts > R also: engine93sp3 codes / scales vs engine93sp2 (10-per-word 3-bit
   layout) after prefill, codes unpacked from each layout: bitwise equal.
   Then logits: fake B = 1 greedy reference, engine93sp3 forced at B = 1 (gap / argmax / margins per step).
 - (b) bitwise B1 vs B8 / 24 / 128 of the forced logits (B 24 / 128 queues mix short and long rows).
 - (c) measured packed bytes per token (buffer bytes / Tmax / row) == kvlayout.kv_bytes_per_token(cfg, 'sp3') exactly; ratio to
   the search_tf5 formula and to the sp2 layout.
  python accept93sp3.py --cfg knap5.155|grid5.155 --Bs 1,8,24,128 [--ntok 1024] --out <dir>   (cwd = search_tf5, env code/env.sh)"""
import argparse, json, os, sys, time
sys.path.insert(0, os.getcwd())
import numpy as np, torch
import engine85 as E85, engine93x as X, engine93sp as SP, engine93sp2 as SP2, engine93sp3 as SP3, fake93k3 as FK3, kvlayout as KL
from transformers import AutoTokenizer
ap = argparse.ArgumentParser(); ap.add_argument('--cfg', required=True); ap.add_argument('--Bs', default='1,8,24,128')
ap.add_argument('--ntok', type=int, default=1024); ap.add_argument('--out', required=True); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
t00 = time.time()
tok = AutoTokenizer.from_pretrained('/SSD/huggingface/Qwen/Qwen3-8B')
SUF = '\nPlease reason step by step, and put your final answer within \\boxed{}.'
chat = lambda u: tok.apply_chat_template([{'role': 'user', 'content': u}], tokenize=False, add_generation_prompt=True, enable_thinking=True)
PROB = [x['problem'] for x in json.load(open(os.environ['E89'] + '/results/items/math.json'))]
single = lambda j: dict(problem=PROB[j], ids=tok(chat(PROB[j] + SUF), add_special_tokens=False).input_ids)
def build(start, target):
    j = start; txt = []
    while True:
        txt.append(PROB[j % len(PROB)]); j += 1
        u = 'Solve the last of these problems.\n\n' + '\n\n'.join(f'Problem {i + 1}: {t}' for i, t in enumerate(txt))
        ids = tok(chat(u + SUF), add_special_tokens=False).input_ids
        if len(ids) >= target: return dict(problem=u, ids=ids)
SG = [single(j) for j in range(len(PROB))]
short = []                                                  # three problems as they are, <= R tokens, from three length bands
for lo, hi in ((0, 80), (81, 110), (111, 128)):
    short.append(next(x for x in SG if lo <= len(x['ids']) <= hi and x not in short))
longs = [build(37 * j, T) for j, T in enumerate((300, 600, 1200, 2200, 3000))]
tests = [dict(x, test=j, idx=100000 + j, cap=a.ntok) for j, x in enumerate(short + longs)]
rng0 = np.random.default_rng(931)
rest = [dict(SG[int(rng0.integers(0, len(SG)))], idx=200000 + i) if i % 2 == 0 else dict(build(int(rng0.integers(0, len(PROB))), int(rng0.integers(130, 1500))), idx=200000 + i)
        for i in range(160)]
def queue(B):
    rng = np.random.default_rng(93); nf = max(40, B + 16); perm = rng.permutation(len(rest))
    fill = [dict(rest[perm[i % len(perm)]], test=None, cap=int(rng.integers(40, 900))) for i in range(nf)]
    pos = np.linspace(0, nf, 8).round().astype(int).tolist(); q = list(fill)
    for k, (p, t) in enumerate(zip(pos, tests)): q.insert(p + k, t)
    return q
print('[acc] test prompt lengths', [len(t['ids']) for t in tests], 'fillers <= R:', sum(len(x['ids']) <= X.R for x in rest), '/', len(rest), flush=True)


def deq(code, s_, m_):
    return ((code.float() * s_.float()).to(torch.bfloat16).float() + m_.float()).to(torch.bfloat16)


@torch.no_grad()
def storage_check(model, tests, FKR, M):
    """per test: engine93sp3 prefill + M forced decode steps (B = 1). The raw K / V the packed engine received (prefill forward +
    each step's ring entry) are recorded; the fake rule (fake93k3._store_raw, with the packed engine's final masks) is applied to
    the SAME raw K / V over all N = n + M positions and compared with the packed storage (decode K / V differ between the two
    paths' own runs, so identical inputs are needed for an exact check). Masks: fake93k3 run with the same forced tokens vs packed.
    Prompts > R also: codes / scales vs engine93sp2 (10-per-word layout) after prefill, same Tmax."""
    fe = FK3.Engine(model); pe = SP3.Engine(model); xe = X.Engine(model, mode='fake'); se = SP2.Engine(model); per = []; codes = []
    for t in tests:
        n = len(t['ids']); gen = FKR[t['test']]['gen']; N = n + M; TM = N + 16
        pe.alloc(1, TM); pe.prefill(t['ids'], 0)
        if n > X.R:
            se.alloc(1, TM); se.prefill(t['ids'], 0); ke0 = (n // X.R) * X.R; ve0 = n - X.R
            for l in range(pe.nl):
                P, Q = pe.P, se.P; kb, vb, kg, vg = P['kb'][l], P['vb'][l], P['kg'][l], P['vg'][l]; c = dict(test=t['test'], layer=l, kb=kb, vb=vb)
                c2 = SP3.unpack_words(Q['Kq'][l][0][:, :, :ke0 // 128 * X.wpw(kb)].reshape(8, se.dk[l], ke0 // 128, X.wpw(kb)), kb, 128).reshape(8, se.dk[l], ke0)
                c['k_codes_equal'] = bool(torch.equal(pe.k_codes(l, 0, ke0), c2))
                c['k_scales_equal'] = bool(torch.equal(P['Ks'][l][0][:, :, :ke0 // kg], Q['Ks'][l][0][:, :, :ke0 // kg]) and torch.equal(P['Km'][l][0][:, :, :ke0 // kg], Q['Km'][l][0][:, :, :ke0 // kg]))
                if ve0 > X.SINK:
                    p = torch.arange(X.SINK, ve0, device='cuda')
                    c['v_codes_equal'] = bool(torch.equal(pe.v_codes(l, 0, p), SP3.unpack_words(Q['Vq'][l][0][:, p], vb, se.dv[l])))
                    c['v_scales_equal'] = bool(torch.equal(P['Vs'][l][0][:, p], Q['Vs'][l][0][:, p]) and torch.equal(P['Vm'][l][0][:, p], Q['Vm'][l][0][:, p]))
                codes.append(c)
            se.free()
        xm = None
        if n > X.R:
            xe.alloc(1, n + 16); xe.prefill(t['ids'], 0); xm = (xe.km[:, 0].clone(), xe.vm[:, 0].clone()); xe.free()
        _, ks, vs, _ = pe._fwd(t['ids'])                                   # raw prefill K / V (same batch-1 forward as prefill)
        Kh = [[ks[l][0]] for l in range(pe.nl)]; Vh = [[vs[l][0]] for l in range(pe.nl)]; del ks, vs
        for i in range(M):                                                # forced decode; record the raw K / V of position n + i
            pe.step([gen[i]], [n + i]); p_ = n + i
            for l in range(pe.nl): Kh[l].append(pe.P['Krg'][l][0, :, p_ % X.R][:, None].clone()); Vh[l].append(pe.P['Vrg'][l][0, :, p_ % (2 * X.R)][:, None].clone())
        fe.alloc(1, TM); fe.prefill(t['ids'], 0)                          # fake path's own masks (same forced tokens)
        for i in range(M): fe.step([gen[i]], [n + i])
        fkm, fvm = fe.km[:, 0].clone(), fe.vm[:, 0].clone(); nd_f = len(fe.dec_log); fe.dec_log = []; fe.free()
        fe.alloc(1, TM); fe.km[:, 0] = pe.km[:, 0]; fe.vm[:, 0] = pe.vm[:, 0]; fe.dec[0] = True
        for l in range(pe.nl): fe._store_raw(l, 0, torch.cat(Kh[l], 1), torch.cat(Vh[l], 1), N)
        del Kh, Vh
        P = pe.P; ke = (N // X.R) * X.R; ve = N - X.R
        for l in range(pe.nl):
            kb, kg, vb, vg, f = P['kb'][l], P['kg'][l], P['vb'][l], P['vg'][l], P['fk'][l]
            r = dict(test=t['test'], n=n, N=N, layer=l, kp=pe.kpd[l], vp=pe.vpd[l], deferred=n < X.R and pe.prune,
                     kmask_equal=bool(torch.equal(fkm[l], pe.km[l, 0])), vmask_equal=bool(torch.equal(fvm[l], pe.vm[l, 0])),
                     k_pruned=int((pe.km[l, 0] == 0).sum()), v_pruned=int((pe.vm[l, 0] == 0).sum()))
            if xm is not None: r['masks_equal_old_rule'] = bool(torch.equal(xm[0][l], pe.km[l, 0]) and torch.equal(xm[1][l], pe.vm[l, 0]))
            if ke > 0:
                p = torch.arange(ke, device='cuda'); code = pe.k_codes(l, 0, ke)
                d_ = deq(code, P['Ks'][l][0][:, :, p // kg], P['Km'][l][0][:, :, p // kg])
                idx = pe.ki[l][0]; dk = idx.shape[1]
                kp = torch.zeros(8, ke, 128, device='cuda', dtype=torch.bfloat16).scatter_(-1, idx[:, None, :].expand(8, ke, dk), d_.transpose(1, 2) @ pe.HK[l].T)
                kp[:, :f] = P['Ksk'][l][0][:, :f]
                kf = fe.K[l][0, :, :ke]; d = (kp.float() - kf.float()).abs()
                r.update(k_n=kf.numel(), k_exact=float((d == 0).float().mean()), k_maxabs=float(d.max()),
                         k_pruned_zero_both=bool(((kf * (1 - pe.km[l, 0][:, None, :])) == 0).all() and ((kp * (1 - pe.km[l, 0][:, None, :])) == 0).all()))
            if ve > 0:
                dv = pe.dv[l]; p = torch.arange(ve, device='cuda'); dd = torch.arange(dv, device='cuda')
                code = pe.v_codes(l, 0, p); d_ = deq(code, P['Vs'][l][0][:, p][:, :, dd // vg], P['Vm'][l][0][:, p][:, :, dd // vg])
                idx = pe.vi[l][0]; vpk = torch.zeros(8, ve, 128, device='cuda', dtype=torch.bfloat16).scatter_(-1, idx[:, None, :].expand(8, ve, dv), d_ @ pe.HV[l].T)
                ns = min(X.SINK, ve); vpk[:, :ns] = P['Vsk'][l][0][:, :ns]
                vf = fe.V[l][0, :, :ve]; d = (vpk.float() - vf.float()).abs()
                r.update(v_n=vf.numel(), v_exact=float((d == 0).float().mean()), v_maxabs=float(d.max()),
                         v_pruned_zero_both=bool(((vf * (1 - pe.vm[l, 0][:, None, :])) == 0).all() and ((vpk * (1 - pe.vm[l, 0][:, None, :])) == 0).all()))
            per.append(r)
        per[-1]['n_deferred_decisions'] = dict(fake=nd_f, packed=len(pe.dec_log)); pe.dec_log = []
        fe.free(); pe.free()
    ks = [x for x in per if 'k_exact' in x]; vs = [x for x in per if 'v_exact' in x]
    by = lambda c, key: [x[key] for x in c]
    summ = dict(M=M, n_layer_prompts=len(per), masks_equal=all(x['kmask_equal'] and x['vmask_equal'] for x in per),
                masks_equal_old_rule_long=all(x.get('masks_equal_old_rule', True) for x in per),
                k_exact_min=min(by(ks, 'k_exact')) if ks else None, k_maxabs=max(by(ks, 'k_maxabs')) if ks else None,
                v_exact_min=min(by(vs, 'v_exact')) if vs else None, v_maxabs=max(by(vs, 'v_maxabs')) if vs else None,
                pruned_zero_both=all(x.get('k_pruned_zero_both', True) and x.get('v_pruned_zero_both', True) for x in per),
                short_rows_pruned=sum(1 for x in per if x['deferred'] and (x['k_pruned'] or x['v_pruned'])),
                short_k_exact_min=min([x['k_exact'] for x in ks if x['deferred']], default=None),
                short_v_exact_min=min([x['v_exact'] for x in vs if x['deferred']], default=None),
                codes_vs_sp2_layer_prompts=len(codes), codes_vs_sp2_all_equal=all(c['k_codes_equal'] and c['k_scales_equal'] and c.get('v_codes_equal', True) and c.get('v_scales_equal', True) for c in codes),
                codes_vs_sp2_k3_layer_prompts=sum(c['kb'] == 3 for c in codes), codes_vs_sp2_v3_layer_prompts=sum(c['vb'] == 3 and 'v_codes_equal' in c for c in codes))
    return dict(summary=summ, per=per, codes=codes)


ev, cfg = E85.build_ev(); model = ev.sample(E85.arch_of(a.cfg, cfg['linear'])); ev.awq_tm.master = None; ev.awq_tm = None; torch.cuda.empty_cache()
KV = SP.set_arch_kv(model, None)
_e = SP3.Engine(model); _e.alloc(32, 16384); MB = _e.kv_packed_bytes(); _e.free(); del _e
_e = SP2.Engine(model); _e.alloc(32, 16384); MB['sp2_per_token_measured'] = _e.kv_packed_bytes()['per_token']; _e.free(); del _e; torch.cuda.empty_cache()
MB.update(kvlayout_sp3=KL.kv_bytes_per_token(KV, 'sp3'), kvlayout_sp2=KL.kv_bytes_per_token(KV, 'sp2'), formula_per_token=KL.formula_per_token(KV),
          kvlayout_raw_per_row=KL.raw_per_row(len(KV['kb'])), breakdown=KL.breakdown(KV))
MB.update(exact_sp3=MB['per_token'] == MB['kvlayout_sp3'], exact_sp2=MB['sp2_per_token_measured'] == MB['kvlayout_sp2'], exact_raw=MB['raw_per_row'] == MB['kvlayout_raw_per_row'],
          ratio_sp3_over_formula=MB['per_token'] / MB['formula_per_token'], ratio_sp2_over_formula=MB['sp2_per_token_measured'] / MB['formula_per_token'],
          ratio_sp3_over_sp2=MB['per_token'] / MB['sp2_per_token_measured'])
print('[acc] kvbytes', json.dumps(MB), flush=True)
print('[acc] cfg', a.cfg, json.dumps(KV), flush=True)
W = torch.randint(1, 2 ** 31 - 1, (model.config.vocab_size,), device='cuda', generator=torch.Generator('cuda').manual_seed(93), dtype=torch.int64)
cs_of = lambda x: (x.view(torch.int32).to(torch.int64) * W).sum(1)

# ---- 1. reference: fake93k3, B = 1
eng = FK3.Engine(model); FK = {}
for t in tests:
    rows = []; eng.on_step = lambda act, lg, prefill=False: rows.append(lg[0].float().cpu())
    eng.alloc(1, len(t['ids']) + a.ntok + 16); got = {}
    eng.run([t], a.ntok, greedy=True, seed=93, on_done=lambda it, r: got.update(r), stops=(), log=lambda m: None); eng.free()
    FK[t['test']] = dict(gen=got['gen_ids'], lg=rows, margins=got['margins'], dec=eng.dec_log[:]); eng.dec_log = []; assert len(rows) == a.ntok
    print(f"[acc] ref(fake93k3) test {t['test']} len {len(t['ids'])} done {time.time() - t00:.0f}s", flush=True)
nan_fake = {k: int(sum(torch.isnan(r).any().item() for r in v['lg'])) for k, v in FK.items()}
del eng; torch.cuda.empty_cache()

STORE = storage_check(model, tests, FK, min(200, a.ntok))
print('[acc] storage', json.dumps(STORE['summary']), flush=True)
# ---- 2. packed, forced tokens
eng = SP3.Engine(model); rec = {}; gap = {}; wall = {}; ndec = {}
for B in map(int, a.Bs.split(',')):
    ft = [dict(t, force=FK[t['test']]['gen']) for t in tests]
    groups = [[t] for t in ft] if B == 1 else ([ft] if B == 8 else [[dict(x, force=FK[x['test']]['gen']) if x.get('test') is not None else x for x in queue(B)]])
    R_ = {t['test']: dict(cs=[], am=[], top2=[]) for t in tests}; G_ = {t['test']: [] for t in tests}
    def on_step(act, lg, prefill=False):
        ix = [i for i, st in enumerate(act) if st['it'].get('test') is not None]
        if not ix: return
        x = lg[ix].float().contiguous(); cs = cs_of(x); tv, ti = x.topk(2)
        for j, i in enumerate(ix):
            tid = act[i]['it']['test']; r = R_[tid]; step = len(r['cs'])
            r['cs'].append(int(cs[j])); r['am'].append(int(ti[j, 0])); r['top2'].append([float(tv[j, 0]), float(tv[j, 1])])
            if B == 1:
                f = FK[tid]['lg'][step].to(x.device); d = (x[j] - f).abs()
                G_[tid].append(dict(max_abs=float(d.max()), am_agree=int(f.argmax()) == int(ti[j, 0]), fake_margin=float(f.topk(2).values.diff().abs()),
                                    packed_margin=float(tv[j, 0] - tv[j, 1]), nan=bool(torch.isnan(x[j]).any())))
    eng.on_step = on_step; ts = time.time(); ntok = [0]; nd0 = len(eng.dec_log)
    for grp in groups:
        eng.alloc(min(B, len(grp)), max(len(x['ids']) for x in grp) + 900 + a.ntok + 16)
        eng.run(grp, a.ntok, greedy=True, seed=93, on_done=lambda it, r: ntok.__setitem__(0, ntok[0] + r['n_tokens']), stops=(), log=lambda m: print(m, flush=True))
        ndec[B] = ndec.get(B, 0) + len(eng.dec_log); eng.dec_log = []
        eng.free()
    wall[B] = time.time() - ts; rec[B] = R_
    if B == 1: gap = G_
    assert all(len(R_[t['test']]['cs']) == a.ntok for t in tests), [len(R_[t['test']]['cs']) for t in tests]
    print(f'[acc] {a.cfg} packed B={B} {wall[B]:.0f}s {ntok[0]} tokens, deferred mask decisions {ndec[B]}', flush=True)

cmp = {}
for B in rec:
    if B == 1: continue
    per = []
    for t in tests:
        r1, rb = rec[1][t['test']], rec[B][t['test']]; d = [i for i, (x, y) in enumerate(zip(r1['cs'], rb['cs'])) if x != y]
        per.append(dict(test=t['test'], prompt_len=len(t['ids']), n_diff_steps=len(d), first_diff_step=d[0] if d else None))
    cmp[f'B1_vs_B{B}'] = dict(all_bitwise=all(p['n_diff_steps'] == 0 for p in per), per_prompt=per)
gsum = []
for t in tests:
    g = gap[t['test']]; ma = [x['max_abs'] for x in g]; dis = [i for i, x in enumerate(g) if not x['am_agree']]; n = len(t['ids'])
    pre = [x['max_abs'] for i, x in enumerate(g) if n + i < X.R]; post = [x['max_abs'] for i, x in enumerate(g) if n + i >= X.R]
    gsum.append(dict(test=t['test'], prompt_len=n, short=n <= X.R, max_logit_gap=max(ma), median_logit_gap=float(np.median(ma)),
                     max_gap_before_row_128=max(pre, default=None), max_gap_from_row_128=max(post, default=None),
                     argmax_agree=1 - len(dis) / len(g), n_disagree=len(dis), disagree_steps=dis[:20],
                     fake_margin_at_disagree=[round(g[i]['fake_margin'], 3) for i in dis[:20]], packed_margin_at_disagree=[round(g[i]['packed_margin'], 3) for i in dis[:20]],
                     packed_nan_steps=sum(x['nan'] for x in g), fake_nan_steps=nan_fake[t['test']], fake_deferred_decisions=len(FK[t['test']]['dec'])))
out = dict(cfg=a.cfg, kv=KV, kv_bytes=MB, test_prompt_lens=[len(t['ids']) for t in tests], storage=dict(summary=STORE['summary'], per=STORE['per']),
           codes_vs_sp2=STORE['codes'], ntok=a.ntok, wall_s=wall, deferred_decisions_by_B=ndec, cmp=cmp, packed_vs_fake=gsum,
           fake_text={t['test']: tok.decode(FK[t['test']]['gen'][:200]) for t in tests},
           test_prompt_text={t['test']: t['problem'][-300:] for t in tests}, gen_len={t['test']: len(FK[t['test']]['gen']) for t in tests})
json.dump(out, open(f'{a.out}/{a.cfg}_summary.json', 'w'), indent=1)
json.dump(dict(rec={str(k): v for k, v in rec.items()}, gap=gap), open(f'{a.out}/{a.cfg}_steps.json', 'w'))
print('[acc]', a.cfg, json.dumps({k: v['all_bitwise'] for k, v in cmp.items()}), json.dumps([(x['max_logit_gap'], x['argmax_agree']) for x in gsum]), flush=True)
print(f'[acc] done {time.time() - t00:.0f}s', flush=True)
