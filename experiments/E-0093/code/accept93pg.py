"""E-0093 step 15 acceptance of engine93pg (progressive KV4 -> KV2) vs fake93pg, cfg w4kv4 (dense AWQ W4, packed W GEMM).
Prompts and fillers as accept93sp3 (3 short <= 128, 5 long 300-3000 tokens; fillers half short, half 130-1500).
 (k) known answer: engine93pg with s >= L (never switches) vs engine93sw on w4kv4, forced tokens, B 1: logits bitwise equal.
 (a) storage: per test prompt and per switch s in --Sa: engine93pg prefill + M forced steps (B 1); the raw K / V it received are
     recorded; the fake rule is applied to the SAME raw K / V: fake93pg stores the first n0 + s positions at KV4 (fake93k3
     _store_raw), re-quantizes them (fake93pg.requant), and quantizes the later K groups / V tokens from raw at KV2. The packed
     KV2 storage (dequantized, un-rotated) is compared with it over the K quantized region [fk, ke) and V [SINK, ve), split into
     positions re-quantized at the switch and positions quantized after it. Also: codes / scales left at KV4 before the switch
     (s large) vs fake KV4.
 (g) logits: fake93pg B 1 greedy reference (switch s = --S), engine93pg forced to its tokens at B 1: gap / argmax / margins per
     step, before and after the row's switch.
 (b) bitwise B 1 vs B 8 / 24 (B 24 queue with fillers, own caps 40-900; rows switch at different global steps) and vs B 1 without
     CUDA graphs, checksums of every logits row.
  python accept93pg.py --S 384 --Sa 0,100 --M 300 --ntok 1024 --Bs 1,8,24 --out <dir>"""
import argparse, json, os, sys, time
sys.path.insert(0, os.getcwd())
import numpy as np, torch
import engine93x as X, engine93sw as SW, engine93pg as PG, fake93pg as FPG
from engine93sp2 import deq_t
from engine93sp3 import unpackc, wpk
from transformers import AutoTokenizer
ap = argparse.ArgumentParser(); ap.add_argument('--S', type=int, default=384); ap.add_argument('--Sa', default='0,100')
ap.add_argument('--M', type=int, default=300); ap.add_argument('--ntok', type=int, default=1024); ap.add_argument('--Bs', default='1,8,24')
ap.add_argument('--ntest', type=int, default=8); ap.add_argument('--nog', type=int, default=2); ap.add_argument('--tests', default=''); ap.add_argument('--out', required=True); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True); t00 = time.time(); R, SINK = X.R, X.SINK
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
short = []
for lo, hi in ((0, 80), (81, 110), (111, 128)):
    short.append(next(x for x in SG if lo <= len(x['ids']) <= hi and x not in short))
longs = [build(37 * j, T) for j, T in enumerate((300, 600, 1200, 2200, 3000))]
tests = [dict(x, test=j, idx=100000 + j, cap=a.ntok) for j, x in enumerate(short + longs)][:a.ntest]
if a.tests: tests = [dict(x, test=j, idx=100000 + j, cap=a.ntok) for j, x in enumerate(short + longs) if j in set(map(int, a.tests.split(',')))]   # step 15 fix: prompts > 128 tokens so K groups exist before and after the switch
rng0 = np.random.default_rng(931)
rest = [dict(SG[int(rng0.integers(0, len(SG)))], idx=200000 + i) if i % 2 == 0 else dict(build(int(rng0.integers(0, len(PROB))), int(rng0.integers(130, 1500))), idx=200000 + i)
        for i in range(160)]
def queue(B):
    rng = np.random.default_rng(93); nf = max(40, B + 16); perm = rng.permutation(len(rest))
    fill = [dict(rest[perm[i % len(perm)]], test=None, cap=int(rng.integers(40, 900))) for i in range(nf)]
    pos = np.linspace(0, nf, len(tests)).round().astype(int).tolist(); q = list(fill)
    for k, (p, t) in enumerate(zip(pos, tests)): q.insert(p + k, t)
    return q
PRES = PG.r128(max(len(x['ids']) for x in tests + rest)); LCAP = a.ntok
print('[acc] test prompt lengths', [len(t['ids']) for t in tests], 'p', PRES, 'L', LCAP, 'S', a.S, flush=True)

ev, cfg, model, info = SW.build('w4kv4', keep_fake=False)
W = torch.randint(1, 2 ** 31 - 1, (model.config.vocab_size,), device='cuda', generator=torch.Generator('cuda').manual_seed(93), dtype=torch.int64)
cs_of = lambda x: (x.view(torch.int32).to(torch.int64) * W).sum(1)
OUT = dict(p=PRES, L=LCAP, S=a.S, Sa=a.Sa, M=a.M, ntok=a.ntok, test_prompt_lens=[len(t['ids']) for t in tests])
def dump(): json.dump(OUT, open(f'{a.out}/pg_summary.json', 'w'), indent=1)


def run_forced(eng, items, B, Tm, rec_lg=False):
    """eng.run on items (forced tokens in item['force']); returns per test: checksums, argmax, top2 (+ logits rows if rec_lg)."""
    Rr = {t['test']: dict(cs=[], am=[], top2=[], lg=[]) for t in items if t.get('test') is not None}
    def on_step(act, lg, prefill=False):
        ix = [i for i, st in enumerate(act) if st['it'].get('test') is not None]
        if not ix: return
        x = lg[ix].float().contiguous(); cs = cs_of(x); tv, ti = x.topk(2)
        for j, i in enumerate(ix):
            r = Rr[act[i]['it']['test']]; r['cs'].append(int(cs[j])); r['am'].append(int(ti[j, 0])); r['top2'].append([float(tv[j, 0]), float(tv[j, 1])])
            if rec_lg: r['lg'].append(x[j].cpu())
    eng.on_step = on_step; eng.alloc(min(B, len(items)), Tm)
    eng.run(items, a.ntok, greedy=True, seed=93, on_done=lambda it, r: None, stops=(), log=lambda m: print(m, flush=True))
    sw = list(eng.switch_log) if hasattr(eng, 'switch_log') else []; eng.free(); eng.on_step = None
    return Rr, sw


# ---- (g) reference: fake93pg, B 1 greedy, switch at S
fe = FPG.Engine(model, a.S, PRES, LCAP); FK = {}
for t in tests:
    rows = []; fe.on_step = lambda act, lg, prefill=False: rows.append(lg[0].float().cpu())
    fe.alloc(1, len(t['ids']) + a.ntok + 16); got = {}
    fe.run([t], a.ntok, greedy=True, seed=93, on_done=lambda it, r: got.update(r), stops=(), log=lambda m: None)
    FK[t['test']] = dict(gen=got['gen_ids'], lg=rows, margins=got['margins'], switch=list(fe.switch_log)); fe.free()
    print(f"[acc] ref(fake93pg) test {t['test']} len {len(t['ids'])} switch {FK[t['test']]['switch']} {time.time() - t00:.0f}s", flush=True)
fe.on_step = None

# ---- (k) known answer: pg with s >= L vs sw, w4kv4, B 1, forced
ka = []
for t in tests[:3] + tests[-1:]:
    it = [dict(t, force=FK[t['test']]['gen'])]; TM = len(t['ids']) + a.ntok + 16
    r_sw, _ = run_forced(SW.Engine(model), it, 1, TM)
    e = PG.Engine(model, 10 ** 6, PRES, LCAP); r_pg, sl = run_forced(e, it, 1, TM); del e
    x, y = r_sw[t['test']]['cs'], r_pg[t['test']]['cs']
    ka.append(dict(test=t['test'], n=len(x), bitwise=x == y, first_diff=next((i for i, (u, v) in enumerate(zip(x, y)) if u != v), None), switches=sl))
OUT['known_answer_static_vs_sw'] = ka; dump(); print('[acc] known answer (pg s>=L vs sw w4kv4)', json.dumps(ka), flush=True)


# ---- (a) storage
def deqK(V, l, r, ke, f, HK):
    kb, kg = V['kb'][l], V['kg'][l]; dk = 128
    c = unpackc(V['Kq'][l][r][:, :, :ke // 128 * wpk(kb)].reshape(8, dk, ke // 128, wpk(kb)), kb, 128).reshape(8, dk, ke)[:, :, f:]
    sc = V['Ks'][l][r][:, :, f // kg:ke // kg].repeat_interleave(kg, -1); mn = V['Km'][l][r][:, :, f // kg:ke // kg].repeat_interleave(kg, -1)
    return deq_t(c, sc, mn).transpose(1, 2) @ HK.T

def deqV(V, l, r, v0, ve, HV):
    vb, vg = V['vb'][l], V['vg'][l]; c = unpackc(V['Vq'][l][r][:, v0:ve], vb, 128)
    return deq_t(c, V['Vs'][l][r][:, v0:ve].repeat_interleave(vg, -1), V['Vm'][l][r][:, v0:ve].repeat_interleave(vg, -1)) @ HV.T

@torch.no_grad()
def storage_check(Sa, M):
    per = []
    for t in tests:
        n = len(t['ids']); gen = FK[t['test']]['gen']; N = n + M; TM = N + 16
        pe = PG.Engine(model, Sa, PRES, M); pe.alloc(1, TM); pe.prefill(t['ids'], 0)
        _, ks, vs, _ = pe._fwd(t['ids'])
        Kh = [[ks[l][0]] for l in range(pe.nl)]; Vh = [[vs[l][0]] for l in range(pe.nl)]; del ks, vs
        for i in range(M):
            pe.step([gen[i]], [n + i]); p_ = n + i
            for l in range(pe.nl): Kh[l].append(pe.P['Krg'][l][0, :, p_ % R][:, None].clone()); Vh[l].append(pe.P['Vrg'][l][0, :, p_ % (2 * R)][:, None].clone())
        Ns = pe.switch_log[0][1] if pe.switch_log else None
        fe = FPG.Engine(model, Sa, PRES, M); fe.alloc(1, TM); fe.dec[0] = True; fe.n0[0] = n
        Kr = [torch.cat(Kh[l], 1) for l in range(pe.nl)]; Vr = [torch.cat(Vh[l], 1) for l in range(pe.nl)]; del Kh, Vh
        if Ns is None:                                            # never switched: KV4 storage vs fake KV4
            for l in range(pe.nl): fe._store_raw(l, 0, Kr[l], Vr[l], N)
            V_ = pe.P; ks_ = vs_ = 0
        else:
            for l in range(pe.nl): fe._store_raw(l, 0, Kr[l][:, :Ns], Vr[l][:, :Ns], Ns)
            fe.requant(0, Ns); ks_ = (Ns // R) * R; vs_ = Ns - R
            for l in range(pe.nl):
                for a_ in range(ks_, (N // R) * R, R):
                    f0 = fe.fk[l] if a_ == 0 else 0; fe.K[l][0, :, a_ + f0:a_ + R] = fe._fk(l, 0, Kr[l][:, a_ + f0:a_ + R])
                for p_ in range(max(vs_, 0), N - R):
                    fe.V[l][0, :, p_] = Vr[l][:, p_] if p_ < SINK else fe._fv(l, 0, Vr[l][:, p_:p_ + 1].clone())[:, 0]
            V_ = pe.Q
        ke, ve = (N // R) * R, N - R
        for l in range(pe.nl):
            f = pe.P['fk'][l]; r = dict(test=t['test'], n=n, N=N, S=Sa, switched_at=Ns, layer=l)
            if ke > f:
                kp = deqK(V_, l, 0, ke, f, pe.HK[l]); kf = fe.K[l][0, :, f:ke]; d = (kp.float() - kf.float()).abs(); cut = max(0, ks_ - f)
                r.update(k_n=kf.numel(), k_exact=float((d == 0).float().mean()), k_maxabs=float(d.max()),
                         k_exact_requant=float((d[:, :cut] == 0).float().mean()) if cut > 0 else None,
                         k_exact_after=float((d[:, cut:] == 0).float().mean()) if ke - f > cut else None)
            if ve > SINK:
                vp_ = deqV(V_, l, 0, SINK, ve, pe.HV[l]); vf = fe.V[l][0, :, SINK:ve]; d = (vp_.float() - vf.float()).abs(); cut = max(0, vs_ - SINK)
                r.update(v_n=vf.numel(), v_exact=float((d == 0).float().mean()), v_maxabs=float(d.max()),
                         v_exact_requant=float((d[:, :cut] == 0).float().mean()) if cut > 0 else None,
                         v_exact_after=float((d[:, cut:] == 0).float().mean()) if ve - SINK > cut else None,
                         v_nan=bool(torch.isnan(vp_).any()))
            per.append(r)
        fe.free(); pe.free(); del fe, pe, Kr, Vr
        print(f"[acc] storage S={Sa} test {t['test']} done {time.time() - t00:.0f}s", flush=True)
    mn_ = lambda key: min([x[key] for x in per if x.get(key) is not None], default=None)
    mx_ = lambda key: max([x[key] for x in per if x.get(key) is not None], default=None)
    return dict(summary=dict(S=Sa, M=M, n=len(per), k_exact_min=mn_('k_exact'), v_exact_min=mn_('v_exact'), k_maxabs=mx_('k_maxabs'), v_maxabs=mx_('v_maxabs'),
                             k_exact_requant_min=mn_('k_exact_requant'), v_exact_requant_min=mn_('v_exact_requant'),
                             k_exact_after_min=mn_('k_exact_after'), v_exact_after_min=mn_('v_exact_after'),
                             n_switched=len({x['test'] for x in per if x['switched_at'] is not None})), per=per)

ST = {}
for Sa in map(int, a.Sa.split(',')):
    ST[Sa] = storage_check(Sa, a.M); print('[acc] storage', json.dumps(ST[Sa]['summary']), flush=True)
OUT['storage'] = {str(k): v['summary'] for k, v in ST.items()}; dump()
json.dump({str(k): v['per'] for k, v in ST.items()}, open(f'{a.out}/pg_storage_per.json', 'w'))

# ---- (g) + (b): packed forced
rec = {}; sws = {}; gap = {}
for B in map(int, a.Bs.split(',')):
    ft = [dict(t, force=FK[t['test']]['gen']) for t in tests]
    if B == 1:
        R_ = {}; sws[1] = []
        for t in ft:
            e = PG.Engine(model, a.S, PRES, LCAP); r_, sl = run_forced(e, [t], 1, PRES + LCAP, rec_lg=True); R_.update(r_); sws[1] += sl; del e
    else:
        grp = ft if B == 8 else [dict(x, force=FK[x['test']]['gen']) if x.get('test') is not None else x for x in queue(B)]
        e = PG.Engine(model, a.S, PRES, LCAP); R_, sws[B] = run_forced(e, grp, B, PRES + LCAP); del e
    rec[B] = R_; print(f'[acc] packed B={B} done, switches {len(sws[B])} {time.time() - t00:.0f}s', flush=True)
nog = {}
for t in tests[:a.nog]:
    e = PG.Engine(model, a.S, PRES, LCAP, graphs=False); r_, _ = run_forced(e, [dict(t, force=FK[t['test']]['gen'])], 1, PRES + LCAP); nog.update(r_); del e
cmp = {}
for B in rec:
    if B == 1: continue
    per = []
    for t in tests:
        x, y = rec[1][t['test']]['cs'], rec[B][t['test']]['cs']; d = [i for i, (u, v) in enumerate(zip(x, y)) if u != v]
        per.append(dict(test=t['test'], n=len(y), n_diff_steps=len(d), first_diff_step=d[0] if d else None))
    cmp[f'B1_vs_B{B}'] = dict(all_bitwise=all(p['n_diff_steps'] == 0 and p['n'] == a.ntok for p in per), per_prompt=per)
per = []
for tid, r_ in nog.items():
    x, y = rec[1][tid]['cs'], r_['cs']; d = [i for i, (u, v) in enumerate(zip(x, y)) if u != v]
    per.append(dict(test=tid, n=len(y), n_diff_steps=len(d), first_diff_step=d[0] if d else None))
cmp['B1_graph_vs_B1_nograph'] = dict(all_bitwise=all(p['n_diff_steps'] == 0 for p in per), per_prompt=per)
# switch steps per row at B 24 (global step differs by row) - from the logs
sw_rows = {str(B): sws[B] for B in sws}
gsum = []; EX = []
for t in tests:
    tid = t['test']; n = len(t['ids']); P_ = rec[1][tid]; F_ = FK[tid]; rows = []
    for i, (lp, lf) in enumerate(zip(P_['lg'], F_['lg'])):
        d = (lp - lf).abs(); fv, fi = lf.topk(2); pv, pi = lp.topk(2)
        rows.append(dict(step=i, max_abs=float(d.max()), agree=int(fi[0]) == int(pi[0]), fm=float(fv[0] - fv[1]), pm=float(pv[0] - pv[1]),
                         ft=int(fi[0]), pt=int(pi[0]), nan=bool(torch.isnan(lp).any())))
    gap[tid] = rows; s_ = a.S + 1        # logits row i (0 = prefill) picks generated token i + 1; rows <= S are computed before the switch
    pre = [x for x in rows if x['step'] < s_]; post = [x for x in rows if x['step'] >= s_]
    dis = [x for x in rows if not x['agree']]
    f = lambda L_, k: (float(np.max([x[k] for x in L_])) if L_ else None, float(np.median([x[k] for x in L_])) if L_ else None)
    gsum.append(dict(test=tid, prompt_len=n, max_gap=f(rows, 'max_abs')[0], median_gap=f(rows, 'max_abs')[1],
                     pre_switch_max_median=f(pre, 'max_abs'), post_switch_max_median=f(post, 'max_abs'),
                     argmax_agree_pre=(sum(x['agree'] for x in pre) / len(pre)) if pre else None, argmax_agree_post=(sum(x['agree'] for x in post) / len(post)) if post else None,
                     n_disagree=len(dis), fake_margin_at_disagree=[round(x['fm'], 3) for x in dis[:20]], packed_margin_at_disagree=[round(x['pm'], 3) for x in dis[:20]],
                     nan_steps=sum(x['nan'] for x in rows), fake_switch=F_['switch']))
    for x in dis[:2]:
        i = x['step']; ctx = tok.decode(F_['gen'][max(0, i - 12):i])
        EX.append(dict(test=tid, step=i, after_switch=i > a.S, ctx=ctx, fake_tok=tok.decode([x['ft']]), packed_tok=tok.decode([x['pt']]), fake_margin=round(x['fm'], 3), packed_margin=round(x['pm'], 3)))
OUT.update(cmp=cmp, switches=sw_rows, packed_vs_fake=gsum, disagree_examples=EX,
           fake_text={t['test']: tok.decode(FK[t['test']]['gen'][:300]) for t in tests}, fake_text_after_switch={t['test']: tok.decode(FK[t['test']]['gen'][a.S:a.S + 200]) for t in tests})
dump()
json.dump(dict(cs={str(B): {str(k): v['cs'] for k, v in rec[B].items()} for B in rec}, gap={str(k): v for k, v in gap.items()}), open(f'{a.out}/pg_steps.json', 'w'))
print('[acc] cmp', json.dumps({k: v['all_bitwise'] for k, v in cmp.items()}), flush=True)
print('[acc] gaps', json.dumps([(x['test'], x['pre_switch_max_median'], x['post_switch_max_median'], x['argmax_agree_pre'], x['argmax_agree_post']) for x in gsum]), flush=True)
print(f'[acc] done {time.time() - t00:.0f}s', flush=True)
