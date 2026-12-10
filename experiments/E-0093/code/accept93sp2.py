"""E-0093 step 11 acceptance of engine93sp2 (rule (a), kept-width storage) vs fake93k (rot_kept=True) on knap7 / grid344, with LONG
prompts (each test prompt = consecutive MATH problems joined until a target length; 6 of 8 > 512 tokens; fillers 130-1500 tokens,
all > R since rule (a) needs a ThinK mask). Adds the KV-bytes check (measured buffer bytes per token vs the project formula).
Derived from accept93sp.py:
E-0093 step 10 acceptance of engine93sp (ThinK pruning + groups 32/64/128 + per-linear W) vs engine93x FAKE (engine85 rule, same
rotation) on the frozen picks knap7 (knap5.155) / grid344 (grid5.155). Reference = fake B = 1 greedy; tested = engine93sp forced to
the reference tokens at B = 1 / 8 / 24 / 128; plus a storage check after prefill (masks, dequantized stored K / V vs fake buffers).
Derived from accept93s.py (doc below)."""
"""E-0093 step 9 acceptance of engine93s (= accept93x with: reference = engine93x PACKED at B = 1 (its greedy tokens and logits; the
old kernel), tested = engine93s (new kernel + CUDA graphs) at B = 1 / 8 / 24 / 128 forced to the reference tokens; "gap" = engine93s
B = 1 logits vs engine93x packed logits of the same step). Doc of accept93x follows.
E-0093 step 6 acceptance (dense Qwen3-8B, W4 weights + mixed per-layer K / V bits, engine93x).
 1. fake (engine93x mode 'fake' = engine85's fake-quant rule) at B = 1: each of the 8 test prompts alone, greedy, ntok tokens, no
    stop; every step's fp32 logits row kept (CPU).
 2. packed (mode 'packed') at B = 1 / 8 / 24 / 128 with the test rows FORCED to the fake run's tokens (same inputs at every B and
    in both paths). B = 24 / 128: test rows queued among fillers with caps 40..900 (rows finish, move, refill).
    Per test step: 64-bit checksum of the fp32 logits row (bitwise test across B), argmax, top-2; at B = 1 also the gap to the
    fake logits of the same step (max |logit diff| over the vocab, argmax agreement, fake / packed top-1 margin).
  python accept93x.py --cfg mixA|mixB|w4kv2|w4kv4 --Bs 1,8,24,128 --out <dir>      (cwd = search_tf5, env code/env.sh)"""
import argparse, json, os, sys, time
sys.path.insert(0, os.getcwd())
import numpy as np, torch
import engine85 as E85, engine93x as X, engine93sp as SP, engine93sp2 as SP2, fake93k as FK2
from transformers import AutoTokenizer
from accept93x_cfgs import CFGS
ap = argparse.ArgumentParser(); ap.add_argument('--cfg', required=True); ap.add_argument('--Bs', default='1,8,24,128')
ap.add_argument('--ntok', type=int, default=1024); ap.add_argument('--out', required=True); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
t00 = time.time()
tok = AutoTokenizer.from_pretrained('/SSD/huggingface/Qwen/Qwen3-8B')
SUF = '\nPlease reason step by step, and put your final answer within \\boxed{}.'
chat = lambda u: tok.apply_chat_template([{'role': 'user', 'content': u}], tokenize=False, add_generation_prompt=True, enable_thinking=True)
PROB = [x['problem'] for x in json.load(open(os.environ['E89'] + '/results/items/math.json'))]
def build(start, target):
    j = start; txt = []
    while True:
        txt.append(PROB[j % len(PROB)]); j += 1
        u = 'Solve the last of these problems.\n\n' + '\n\n'.join(f'Problem {i + 1}: {t}' for i, t in enumerate(txt))
        ids = tok(chat(u + SUF), add_special_tokens=False).input_ids
        if len(ids) >= target: return dict(problem=u, ids=ids)
TGT = [150, 400, 600, 900, 1200, 1600, 2200, 3000]
tests = [dict(build(37 * j, T), test=j, idx=100000 + j, cap=a.ntok) for j, T in enumerate(TGT)]
rng0 = np.random.default_rng(931); rest = [dict(build(int(rng0.integers(0, len(PROB))), int(rng0.integers(130, 1500))), idx=200000 + i) for i in range(160)]
def queue(B):
    rng = np.random.default_rng(93); nf = max(40, B + 16); perm = rng.permutation(len(rest))
    fill = [dict(rest[perm[i % len(perm)]], test=None, cap=int(rng.integers(40, 900))) for i in range(nf)]
    pos = np.linspace(0, nf, 8).round().astype(int).tolist(); q = list(fill)
    for k, (p, t) in enumerate(zip(pos, tests)): q.insert(p + k, t)
    return q
print('[acc] test prompt lengths', [len(t['ids']) for t in tests], flush=True)


@torch.no_grad()
def storage_check(model, tests):
    """after prefill of each test prompt: fake (engine93x fake) buffers vs engine93sp packed storage dequantized and un-rotated."""
    fe = FK2.Engine(model); xe = X.Engine(model, mode='fake'); pe = SP2.Engine(model); per = []
    for t in tests:
        n = len(t['ids']); fe.alloc(1, n + 16); pe.alloc(1, n + 16); xe.alloc(1, n + 16); fe.prefill(t['ids'], 0); pe.prefill(t['ids'], 0); xe.prefill(t['ids'], 0); P = pe.P
        for l in range(pe.nl):
            kb, kg, vb, vg, f = P['kb'][l], P['kg'][l], P['vb'][l], P['vg'][l], P['fk'][l]; ke = (n // X.R) * X.R; ve = n - X.R
            r = dict(test=t['test'], n=n, layer=l, kp=pe.kpd[l], vp=pe.vpd[l],
                     kmask_equal=bool(torch.equal(fe.km[l, 0], pe.km[l, 0]) and torch.equal(xe.km[l, 0], pe.km[l, 0])), vmask_equal=bool(torch.equal(fe.vm[l, 0], pe.vm[l, 0]) and torch.equal(xe.vm[l, 0], pe.vm[l, 0])),
                     k_pruned=int((pe.km[l, 0] == 0).sum()), v_pruned=int((pe.vm[l, 0] == 0).sum()))
            if ke > 0:
                p = torch.arange(ke, device='cuda'); pf = 32 // kb; w = P['Kq'][l][0][:, :, (p // 128) * X.wpw(kb) + (p % 128) // pf]
                code = (w >> (((p % 128) % pf) * kb)) & ((1 << kb) - 1); s_ = P['Ks'][l][0][:, :, p // kg]; m_ = P['Km'][l][0][:, :, p // kg]
                deq = ((code.float() * s_.float()).to(torch.bfloat16).float() + m_.float()).to(torch.bfloat16)      # (8, dk, T) rotated kept
                idx = pe.ki[l][0]; dk = idx.shape[1]
                kp = torch.zeros(8, ke, 128, device='cuda', dtype=torch.bfloat16).scatter_(-1, idx[:, None, :].expand(8, ke, dk), deq.transpose(1, 2) @ pe.HK[l].T)
                kp[:, :f] = P['Ksk'][l][0][:, :f]
                kf = fe.K[l][0, :, :ke]; d = (kp.float() - kf.float()).abs()
                r.update(k_n=kf.numel(), k_exact=float((d == 0).float().mean()), k_maxabs=float(d.max()), k_relmax=float(d.max() / kf.float().abs().max()),
                         k_pruned_zero_both=bool(((kf * (1 - pe.km[l, 0][:, None, :])) == 0).all() and ((kp * (1 - pe.km[l, 0][:, None, :])) == 0).all()))
            if ve > 0:
                dv = pe.dv[l]; p = torch.arange(ve, device='cuda'); dd = torch.arange(dv, device='cuda'); pf = 32 // vb
                w = P['Vq'][l][0][:, p][:, :, dd // pf]; code = (w >> ((dd % pf) * vb)) & ((1 << vb) - 1)
                s_ = P['Vs'][l][0][:, p][:, :, dd // vg]; m_ = P['Vm'][l][0][:, p][:, :, dd // vg]
                deq = ((code.float() * s_.float()).to(torch.bfloat16).float() + m_.float()).to(torch.bfloat16)
                idx = pe.vi[l][0]; vpk = torch.zeros(8, ve, 128, device='cuda', dtype=torch.bfloat16).scatter_(-1, idx[:, None, :].expand(8, ve, dv), deq @ pe.HV[l].T)
                ns = min(X.SINK, ve); vpk[:, :ns] = P['Vsk'][l][0][:, :ns]
                vf = fe.V[l][0, :, :ve]; d = (vpk.float() - vf.float()).abs()
                r.update(v_n=vf.numel(), v_exact=float((d == 0).float().mean()), v_maxabs=float(d.max()), v_relmax=float(d.max() / vf.float().abs().max()),
                         v_pruned_zero_both=bool(((vf * (1 - pe.vm[l, 0][:, None, :])) == 0).all() and ((vpk * (1 - pe.vm[l, 0][:, None, :])) == 0).all()))
            per.append(r)
        fe.free(); pe.free(); xe.free()
    ks = [x for x in per if 'k_exact' in x]; vs = [x for x in per if 'v_exact' in x]
    summ = dict(n_layer_prompts=len(per), masks_equal=all(x['kmask_equal'] and x['vmask_equal'] for x in per),
                k_exact_min=min(x['k_exact'] for x in ks) if ks else None, k_exact_mean=float(np.mean([x['k_exact'] for x in ks])) if ks else None,
                k_maxabs=max(x['k_maxabs'] for x in ks) if ks else None, v_exact_min=min(x['v_exact'] for x in vs) if vs else None,
                v_exact_mean=float(np.mean([x['v_exact'] for x in vs])) if vs else None, v_maxabs=max(x['v_maxabs'] for x in vs) if vs else None,
                pruned_zero_both=all(x.get('k_pruned_zero_both', True) and x.get('v_pruned_zero_both', True) for x in per),
                n_layers_k_pruned=len({x['layer'] for x in per if x['k_pruned']}), n_layers_v_pruned=len({x['layer'] for x in per if x['v_pruned']}))
    return dict(summary=summ, per=per)

_q = lambda d, b, g: d * b / 8 + d / g * 4           # search_tf5 utils/func.py compute_memory _q_mem, per kv head-dim d
ev, cfg = E85.build_ev(); model = ev.sample(E85.arch_of(a.cfg, cfg['linear'])); ev.awq_tm.master = None; ev.awq_tm = None; torch.cuda.empty_cache()
KV = SP.set_arch_kv(model, None)
_e = SP2.Engine(model); _e.alloc(32, 16384); MB = _e.kv_packed_bytes(); _e.free(); del _e
MB['formula_per_token'] = sum(8 * (_q(128 - (kp if KV['think'] else 0), kb_, kg_)) + 8 * (_q(128 - (vp if KV['think'] else 0), vb_, vg_)) for kp, vp, kb_, kg_, vb_, vg_ in zip(KV['kp'], KV['vp'], KV['kb'], KV['kg'], KV['vb'], KV['vg']))
MB['formula_unpruned_per_token'] = sum(8 * (_q(128, kb_, kg_) + _q(128, vb_, vg_)) for kb_, kg_, vb_, vg_ in zip(KV['kb'], KV['kg'], KV['vb'], KV['vg']))
MB['ratio_measured_over_formula'] = MB['per_token'] / MB['formula_per_token']; print('[acc] kvbytes', json.dumps(MB), flush=True); kb, vb = KV['kb'], KV['vb']
print('[acc] cfg', a.cfg, json.dumps(KV), flush=True)
W = torch.randint(1, 2 ** 31 - 1, (model.config.vocab_size,), device='cuda', generator=torch.Generator('cuda').manual_seed(93), dtype=torch.int64)
cs_of = lambda x: (x.view(torch.int32).to(torch.int64) * W).sum(1)

# ---- 1. reference: engine93x FAKE (engine85 rule), B = 1
eng = FK2.Engine(model); FK = {}
for t in tests:
    rows = []; eng.on_step = lambda act, lg, prefill=False: rows.append(lg[0].float().cpu())
    eng.alloc(1, len(t['ids']) + a.ntok + 16); got = {}
    eng.run([t], a.ntok, greedy=True, seed=93, on_done=lambda it, r: got.update(r), stops=(), log=lambda m: None); eng.free()
    FK[t['test']] = dict(gen=got['gen_ids'], lg=rows); assert len(rows) == a.ntok
    print(f"[acc] ref(fake93k) test {t['test']} len {len(t['ids'])} done {time.time() - t00:.0f}s", flush=True)
nan_fake = {k: int(sum(torch.isnan(r).any().item() for r in v['lg'])) for k, v in FK.items()}

STORE = storage_check(model, tests)
print('[acc] storage', json.dumps(STORE['summary']), flush=True)
# ---- 2. packed, forced tokens
eng = SP2.Engine(model); rec = {}; gap = {}; wall = {}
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
    eng.on_step = on_step; ts = time.time(); ntok = [0]
    for grp in groups:
        eng.alloc(min(B, len(grp)), max(len(x['ids']) for x in grp) + 900 + a.ntok + 16)
        eng.run(grp, a.ntok, greedy=True, seed=93, on_done=lambda it, r: ntok.__setitem__(0, ntok[0] + r['n_tokens']), stops=(), log=lambda m: print(m, flush=True))
        eng.free()
    wall[B] = time.time() - ts; rec[B] = R_
    if B == 1: gap = G_
    assert all(len(R_[t['test']]['cs']) == a.ntok for t in tests), [len(R_[t['test']]['cs']) for t in tests]
    print(f'[acc] {a.cfg} packed B={B} {wall[B]:.0f}s {ntok[0]} tokens', flush=True)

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
    g = gap[t['test']]; ma = [x['max_abs'] for x in g]; dis = [i for i, x in enumerate(g) if not x['am_agree']]
    gsum.append(dict(test=t['test'], prompt_len=len(t['ids']), max_logit_gap=max(ma), median_logit_gap=float(np.median(ma)), argmax_agree=1 - len(dis) / len(g),
                     n_disagree=len(dis), disagree_steps=dis[:20], fake_margin_at_disagree=[round(g[i]['fake_margin'], 3) for i in dis[:20]],
                     packed_nan_steps=sum(x['nan'] for x in g), fake_nan_steps=nan_fake[t['test']]))
out = dict(cfg=a.cfg, kv=KV, kv_bytes=MB, test_prompt_lens=[len(t['ids']) for t in tests], storage=STORE, ntok=a.ntok, wall_s=wall, cmp=cmp, packed_vs_fake=gsum,
           fake_text={t['test']: tok.decode(FK[t['test']]['gen'][:200]) for t in tests[:3]},
           gen_len={t['test']: len(FK[t['test']]['gen']) for t in tests})
json.dump(out, open(f'{a.out}/{a.cfg}_summary.json', 'w'), indent=1)
json.dump(dict(rec={str(k): v for k, v in rec.items()}, gap=gap), open(f'{a.out}/{a.cfg}_steps.json', 'w'))
print('[acc]', a.cfg, json.dumps({k: v['all_bitwise'] for k, v in cmp.items()}), json.dumps([(x['max_logit_gap'], x['argmax_agree']) for x in gsum]), flush=True)
print(f'[acc] done {time.time() - t00:.0f}s', flush=True)
