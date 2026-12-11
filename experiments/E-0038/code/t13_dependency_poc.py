"""T13 / E-0038 (rloop iter 121, S7): dependency-guided placements versus matched placements (C-0134).
Incumbent: s0le archs.csv row with budget 5.762 (the stage-2 pick at the 5.762 GiB cap), Qwen3-8B, 16,384-token context.
Move menu (count preserving, exact bytes): a move swaps the weight setting of one source role between layers s and s2 (s gets the
higher-bit setting of s2) AND swaps the cache setting of K or V between layers t and t2 (t gets the larger-byte setting of t2), s < t.
Role costs are layer independent (e0013_frame.w_cost / kv_cost), so every swap keeps the exact integer bytes and each role's option counts.
Edge of a move = (source role, s) -> (K or V projection, t). Edge score = mean over the 512 scored positions of the graph window of
|margin change| when the source projection's full-precision residual contribution is restored ONLY at the input of layer t's k_proj /
v_proj (margin = logit(top1) - logit(top2) of the unpatched quantized model, token pair fixed before patching).
Source roles: o_proj, gate_proj, up_proj, down_proj (their residual contribution is computed exactly from the layer's own input:
o_proj -> linear delta; gate/up/down -> MLP recomputed with the one source weight at its AWQ-scaled unquantized value). q/k/v sources are
not traced (their contribution passes through the KIVI attention, which cannot be re-run without side effects on the cache).
Dependency arm: edges ranked by measured score; matched arm: the same scores permuted (seed 118) among edges with the same stratum
(source role, receiver role, layer-separation bin, source depth band, receiver depth band, source weight bits, receiver cache bits).
Each arm takes its top 8 edges with distinct endpoints (per edge the partner pair whose endpoint has the smallest canonical arch hash).
Objective: token-mean JSD vs full precision on the last 512 tokens of 16 complete 16,384-token windows (prefill 15,872 tokens through the
KIVI cache, then the 512 scored tokens), the evaluator's existing last-512 JSD protocol. Lowest objective per arm (incl. the incumbent) is
locked before any verdict label is read.
Phases:  --smoke | --phase menu | trace --shard k --nshard n | rank | objective | panel --task T | lockpanel | analyze"""
import argparse, collections, csv, hashlib, json, math, os, random, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); SROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, SROOT); sys.path.insert(0, HERE)
import e0013_frame as F
csv.field_size_limit(10 ** 9)
ap = argparse.ArgumentParser()
ap.add_argument('--smoke', action='store_true'); ap.add_argument('--phase', default=None)
ap.add_argument('--cap', type=float, default=5.762); ap.add_argument('--seed', type=int, default=118)
ap.add_argument('--shard', type=int, default=0); ap.add_argument('--nshard', type=int, default=1)
ap.add_argument('--task', default=None); ap.add_argument('--res', default=None)
a = ap.parse_args()
T0 = time.time()
EXP_HOST = '/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0038'
RES = a.res or (('/NAS/SJ/actquant/rloop/experiments/E-0038/results') if os.path.isdir('/NAS/SJ/actquant') else EXP_HOST + '/results')
E22 = RES.replace('E-0038', 'E-0022')
MP = '/SSD/huggingface/Qwen/Qwen3-8B'; AWQ = 'save/awq_table/Qwen3-8B_w234_g128_pileval128x512_asym_bf16'
S0LE = 'save/awq_table/2611231600_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_s0le/archs.csv'
STATS = 'save/awq_table/bo3/Qwen3-8B_eps_moo4_keep/iter_200.stats'
PARQ = 'data_local/ultrachat/test_sft.parquet'
L = 36; NTOK = 16384; ANS = 512; NWIN = 17; SEP = '\n\n'; K_PICK = 8
SRC_ROLES = ['self_attn.o_proj', 'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj']
TASKS = ['json_kv', 'kilt_nq', 'kilt_triviaqa', 'kilt_hotpotqa', 'icl_banking77', 'icl_clinic150']
M_PANEL = 221; JSONKV_SEED = 2026120438
cfg = F.load_cfg()


def P(*x): print(f'[t13 {time.time() - T0:7.1f}s]', *x, flush=True)
def sha_file(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()
def wjson(p, o):
    os.makedirs(os.path.dirname(p), exist_ok=True); json.dump(o, open(p, 'w'), indent=1, default=str)


# ------------------------------------------------------------------ incumbent, menu, strata (CPU)
def incumbent():
    rows = [r for r in csv.DictReader(open(S0LE)) if abs(float(r['budget']) - a.cap) < 1e-9]
    assert len(rows) == 1, rows
    arch = json.loads(rows[0]['arch_json']); m = F.memory(cfg, arch); assert m <= F.budget_bytes(a.cap), (m, a.cap)
    return arch, int(rows[0]['idx']), m


def kv_opts(arch, tg): return [(b, g, p) for (b, g), p in zip(arch['q'][tg], arch['p'][tg])]
def band(l): return l // 9                                         # 4 depth bands of 9 layers
def sepbin(d): return 0 if d <= 3 else 1 if d <= 8 else 2 if d <= 17 else 3


def role_counts(arch):
    c = {r: sorted(collections.Counter(arch['q']['w'][r]).items()) for r in cfg['linear']}
    for tg in 'kv': c[tg] = sorted(collections.Counter(map(str, kv_opts(arch, tg))).items())
    return c


def apply_move(arch, r, s, s2, tg, t, t2):
    b = json.loads(json.dumps(arch))
    w = b['q']['w'][r]; w[s], w[s2] = w[s2], w[s]
    q = b['q'][tg]; q[t], q[t2] = q[t2], q[t]
    p = b['p'][tg]; p[t], p[t2] = p[t2], p[t]
    return b


def build_menu(arch):
    edges = []
    for r in SRC_ROLES:
        w = arch['q']['w'][r]
        for s in range(L):
            s2s = [x for x in range(L) if w[x] > w[s]]
            if not s2s: continue
            for tg in 'kv':
                o = kv_opts(arch, tg); c = [F.kv_cost(cfg, tg, *x) for x in o]
                for t in range(s + 1, L):
                    t2s = [x for x in range(L) if c[x] > c[t]]
                    if not t2s: continue
                    strat = (r, tg, sepbin(t - s), band(s), band(t), w[s], o[t][0])
                    edges.append(dict(eid=len(edges), r=r, s=s, tg=tg, t=t, s2s=s2s, t2s=t2s, stratum='|'.join(map(str, strat)),
                                      n_moves=len(s2s) * len(t2s)))
    return edges


def edge_endpoint(arch, e):
    """partner pair with the smallest canonical arch hash -> (hash, s2, t2, endpoint arch)"""
    best = None
    for s2 in e['s2s']:
        for t2 in e['t2s']:
            b = apply_move(arch, e['r'], e['s'], s2, e['tg'], e['t'], t2); h = F.arch_key(b)
            if best is None or h < best[0]: best = (h, s2, t2, b)
    return best


def check_endpoint(arch, m0, b):
    return dict(bytes=F.memory(cfg, b), bytes_equal=F.memory(cfg, b) == m0, counts_equal=role_counts(b) == role_counts(arch),
                under_cap=F.memory(cfg, b) <= F.budget_bytes(a.cap),
                edit_distance=sum(x != y for r in cfg['linear'] for x, y in zip(arch['q']['w'][r], b['q']['w'][r]))
                + sum(x != y for tg in 'kv' for x, y in zip(kv_opts(arch, tg), kv_opts(b, tg))))


def permute_scores(edges, score):
    """seeded permutation of edge scores within strata"""
    rng = random.Random(a.seed); by = collections.defaultdict(list)
    for e in edges: by[e['stratum']].append(e['eid'])
    perm = {}
    for k in sorted(by):
        ids = sorted(by[k]); sh = ids[:]; rng.shuffle(sh)
        for i, j in zip(ids, sh): perm[i] = score[j]
    return perm, {k: len(v) for k, v in by.items()}


def pick(arch, edges, score, k=K_PICK):
    """top-k edges by score with distinct endpoints; exact score ties broken by the endpoint's canonical hash"""
    cache = {}
    def ep(e):
        if e['eid'] not in cache: cache[e['eid']] = edge_endpoint(arch, e)
        return cache[e['eid']]
    groups = collections.defaultdict(list)
    for e in edges: groups[score[e['eid']]].append(e)
    out, seen = [], set()
    for sc in sorted(groups, reverse=True):
        for e in sorted(groups[sc], key=lambda e: ep(e)[0] if len(groups[sc]) > 1 else ''):
            h, s2, t2, b = ep(e)
            if h in seen: continue
            seen.add(h); out.append(dict(eid=e['eid'], score=sc, r=e['r'], s=e['s'], s2=s2, tg=e['tg'], t=e['t'], t2=t2, arch_hash=h, arch=b,
                                         signature=dict(w_old=arch['q']['w'][e['r']][e['s']], w_new=arch['q']['w'][e['r']][s2],
                                                        kv_old=kv_opts(arch, e['tg'])[e['t']], kv_new=kv_opts(arch, e['tg'])[t2],
                                                        stratum=e['stratum'])))
            if len(out) == k: return out
    return out


# ------------------------------------------------------------------ calibration windows (CPU, tokenizer only)
def build_windows(tok):
    import pandas as pd
    df = pd.read_parquet(PARQ)
    stream, owner = [], []; i = 0; need = NWIN * NTOK + 4 * NTOK
    while len(stream) < need:
        msgs = [dict(role=m['role'], content=m['content']) for m in df.iloc[i]['messages']]
        ids = tok(tok.apply_chat_template(msgs, tokenize=False) + SEP, add_special_tokens=False).input_ids
        stream += ids; owner += [i] * len(ids); i += 1
    w0 = (0, NTOK); fit_conv = set(owner[0:NTOK])
    st = next(j for j in range(NTOK, len(owner)) if owner[j] not in fit_conv)       # first token of the first conversation not in window 0
    wins = [dict(split='fit', start=0)] + [dict(split='eval', start=st + k * NTOK) for k in range(NWIN - 1)]
    out = []
    for k, w in enumerate(wins):
        ids = stream[w['start']:w['start'] + NTOK]; assert len(ids) == NTOK
        convs = sorted(set(owner[w['start']:w['start'] + NTOK]))
        out.append(dict(k=k, split=w['split'], start=w['start'], ids=ids, conv_first=convs[0], conv_last=convs[-1], n_conv=len(convs),
                        sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest()))
    ev_conv = set(c for w in out[1:] for c in range(w['conv_first'], w['conv_last'] + 1))
    overlap = len(fit_conv & ev_conv)
    return out, dict(n_conversations_read=i, fit_conversations=len(fit_conv), cross_split_overlap=overlap, separator=SEP, parquet_sha256=sha_file(PARQ))


# ------------------------------------------------------------------ GPU machinery
def gpu_setup():
    import torch
    from accelerate import Accelerator
    from evaluator import LlamaEvaluator
    from model.kv_rotation import enable_kv_rotation, self_test
    from utils.func import process_dtype, set_seed
    from transformers import AutoTokenizer
    config = json.load(open('config/qwen3.json'))['Qwen3-8B']; self_test(); enable_kv_rotation(parts='kv'); acc = Accelerator(); set_seed(0)
    ev = LlamaEvaluator(config, accelerator=acc, device_map={'': 0}, model_id=MP, method={'w': ['awq_table'], 'kv': ['kivi', 'think']}, seqlen=2048,
                        min_seqlen=0, n_sample=1, datasets=[], dtype=process_dtype('bfloat16'), bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
                        group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]}, residual_length=128,
                        attn_sink=8, k_quant_scheme='channel', v_quant_scheme='token', loss_func='cross_entropy', awq_table=AWQ)
    tok = AutoTokenizer.from_pretrained(MP, use_fast=True)
    return ev, tok


def layers_of(mod): return mod.model.layers


def fwd_scored(mod, ids):
    """prefill NTOK-ANS tokens through the (KIVI) cache, then the ANS scored tokens; returns float32 logits of the ANS scored predictions"""
    import torch
    x = torch.tensor([ids], device='cuda'); Pn = NTOK - ANS
    with torch.no_grad():
        o1 = mod(x[:, :Pn], attention_mask=torch.ones_like(x[:, :Pn]), use_cache=True, logits_to_keep=1)
        o2 = mod(x[:, Pn:], attention_mask=torch.ones_like(x), past_key_values=o1.past_key_values, use_cache=True)
        lg = torch.cat([o1.logits[0, -1:], o2.logits[0, :-1]], 0).float()
    del o1, o2
    return lg


def fwd_teacher(mod, ids):
    import torch
    x = torch.tensor([ids], device='cuda')
    with torch.no_grad():
        o = mod(x, use_cache=False, logits_to_keep=ANS + 1)
    return o.logits[0, :ANS].float()


def jsd_tok(lq, lp):
    import torch
    q, p = lq.log_softmax(-1), lp.log_softmax(-1)
    m = (0.5 * (q.exp() + p.exp())).clamp_min(1e-7).log()
    return 0.5 * ((q.exp() * (q - m)).sum(-1) + (p.exp() * (p - m)).sum(-1))


def weq(ev, arch_w, i, role):
    """AWQ-scaled, unclipped, unquantized weight of linear `role` in layer i (the full-precision equivalent inside the built model)"""
    import torch
    from quant.awq_table import LINEARS, QKV, GU, DOWN
    tm = ev.awq_tm; W = tm.master[i][role + '.weight'].float().cuda()
    e = tm._entries()[i]
    bl = {n: (4 if int(arch_w[n][i]) >= 16 else int(arch_w[n][i])) for n in LINEARS}
    sc = [e['scale'][g][tuple(bl[n] for n in mem)] for g, mem in (('qkv', QKV), ('gateup', GU), ('down', DOWN))]
    used = []
    for prev, names, s in sc:
        s = s.float().cuda()
        if any(n.endswith(role) for n in names): W = W * s.view(1, -1); used.append(('in', prev))
        if str(prev).endswith(role): W = W / (s.view(-1, 1) + 1e-7); used.append(('out', prev))
    return W.to(torch.bfloat16), used


class Patch:
    """restore source (role, s) FP contribution at the input of layer t's k_proj / v_proj only. zero=True: identity patch (delta = 0)."""
    def __init__(self, mod, role, s, tg, t, W_eq, zero=False):
        import torch, torch.nn.functional as Fn
        self.h, self.delta, self.hs = None, None, []
        Ls = layers_of(mod); ls, lt = Ls[s], Ls[t]
        if role == 'self_attn.o_proj':
            def hk(m, inp, out):
                self.delta = torch.zeros_like(out) if zero else Fn.linear(inp[0], W_eq) - out
            self.hs.append(ls.self_attn.o_proj.register_forward_hook(hk))
        else:
            mlp = ls.mlp; nm = role.split('.')[1]
            def hk(m, inp, out):
                if zero: self.delta = torch.zeros_like(out); return
                x = inp[0]; W = {k: getattr(mlp, k).weight for k in ('gate_proj', 'up_proj', 'down_proj')}; W[nm] = W_eq
                y = Fn.linear(mlp.act_fn(Fn.linear(x, W['gate_proj'])) * Fn.linear(x, W['up_proj']), W['down_proj'])
                self.delta = y - out
            self.hs.append(mlp.register_forward_hook(hk))
        def pre(m, args, kwargs):
            self.h = args[0] if args else kwargs['hidden_states']
        self.hs.append(lt.register_forward_pre_hook(pre, with_kwargs=True))
        proj = lt.self_attn.k_proj if tg == 'k' else lt.self_attn.v_proj
        def ppre(m, args):
            return (lt.input_layernorm(self.h + self.delta),)
        self.hs.append(proj.register_forward_pre_hook(ppre))
    def remove(self):
        for h in self.hs: h.remove()


def margins(lg, pair):
    import torch
    return (lg.gather(1, pair[:, :1]) - lg.gather(1, pair[:, 1:2])).squeeze(1)


def trace_edge(mod, ev, arch, ids, base_m, pair, role, s, tg, t, zero=False):
    import torch
    W, used = weq(ev, arch['q']['w'], s, role)
    lin = getattr(layers_of(mod)[s], role.split('.')[0]); lin = getattr(lin, role.split('.')[1])
    qerr = float((W.float() - lin.weight.float()).norm() / W.float().norm())
    p = Patch(mod, role, s, tg, t, W, zero=zero)
    try: lg = fwd_scored(mod, ids)
    finally: p.remove()
    d = margins(lg, pair) - base_m
    out = dict(score=float(d.abs().mean()), signed=float(d.mean()), maxabs=float(d.abs().max()), w_rel_err=qerr, scale_used=used,
               top1_flips=int((lg.argmax(-1) != pair[:, 0]).sum()))
    del lg, W; torch.cuda.empty_cache()
    return out


def plant_test():
    """two-path synthetic model with the same layer attribute names; restoring the planted source error on one edge only must change a
    signed margin by exactly the injected contribution read through that edge (everything linear, identity norms)."""
    import torch, torch.nn as nn
    torch.manual_seed(118); d = 16
    class Attn(nn.Module):
        def __init__(s):
            super().__init__(); s.k_proj, s.v_proj, s.o_proj = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False)
        def forward(s, x): return s.o_proj(s.v_proj(x) + 0.5 * s.k_proj(x))
    class MLP(nn.Module):
        def __init__(s):
            super().__init__(); s.gate_proj, s.up_proj, s.down_proj = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False)
            s.act_fn = nn.Identity()
        def forward(s, x): return s.down_proj(s.act_fn(s.gate_proj(x)) * 0 + s.up_proj(x))
    class Layer(nn.Module):
        def __init__(s):
            super().__init__(); s.input_layernorm, s.self_attn, s.mlp = nn.Identity(), Attn(), MLP()
        def forward(s, hidden_states):
            h = hidden_states + s.self_attn(s.input_layernorm(hidden_states)); return h + s.mlp(h)
    class Inner(nn.Module):
        def __init__(s): super().__init__(); s.layers = nn.ModuleList([Layer(), Layer()])
    class Toy(nn.Module):
        def __init__(s): super().__init__(); s.model = Inner(); s.head = nn.Linear(d, 2, bias=False)
        def forward(s, x):
            for l in s.model.layers: x = l(x)
            return s.head(x)
    toy = Toy().double(); x = torch.randn(4, d, dtype=torch.double)
    res = {}
    for name, amp in (('big', 1.0), ('small', 0.05)):
        o = toy.model.layers[0].self_attn.o_proj; W_fp = o.weight.detach().clone()
        E = amp * torch.randn_like(W_fp); o.weight.data = W_fp + E               # planted quantization error on layer-0 o_proj
        base = toy(x); mb = base[:, 0] - base[:, 1]
        p = Patch(toy, 'self_attn.o_proj', 0, 'v', 1, W_fp)
        pat = toy(x); p.remove(); mp = pat[:, 0] - pat[:, 1]
        # analytic: residual contribution delta = -(E applied to o_proj input); edge (o_proj@0 -> v_proj@1) carries it through v1, o1, head
        l0, l1 = toy.model.layers
        xin = l0.self_attn.v_proj(x) + 0.5 * l0.self_attn.k_proj(x)
        delta = xin @ (W_fp - (W_fp + E)).T
        through = l1.self_attn.o_proj(l1.self_attn.v_proj(delta))
        through = through + l1.mlp.down_proj(l1.mlp.up_proj(through))                 # the MLP of layer 1 reads the changed residual too
        exp = (toy.head(through)[:, 0] - toy.head(through)[:, 1])
        res[name] = dict(measured=(mp - mb).tolist(), expected=exp.tolist(), max_err=float((mp - mb - exp).abs().max()),
                         score=float((mp - mb).abs().mean()))
        o.weight.data = W_fp
    p0 = Patch(toy, 'self_attn.o_proj', 0, 'v', 1, toy.model.layers[0].self_attn.o_proj.weight.detach().clone(), zero=True)
    ok_id = bool((toy(x) - toy(x)).abs().max() == 0); p0.remove()
    res['identity_toy_exact'] = ok_id
    res['ranking_ok'] = res['big']['score'] > res['small']['score']
    res['pass'] = bool(max(res['big']['max_err'], res['small']['max_err']) < 1e-9 and res['ranking_ok'] and ok_id)
    return res


# ------------------------------------------------------------------ phases
def phase_menu():
    arch, idx, m0 = incumbent(); edges = build_menu(arch)
    strata = collections.Counter(e['stratum'] for e in edges)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MP, use_fast=True)
    wins, winfo = build_windows(tok)
    wjson(f'{RES}/menu/menu.json', dict(incumbent_idx=idx, incumbent_hash=F.arch_key(arch), incumbent_bytes=m0, cap_bytes=F.budget_bytes(a.cap),
                                         n_edges=len(edges), n_moves=sum(e['n_moves'] for e in edges), n_strata=len(strata),
                                         singleton_strata=sum(v == 1 for v in strata.values()), edges_in_singletons=sum(v for v in strata.values() if v == 1),
                                         edges_by_role=collections.Counter(f"{e['r']}->{e['tg']}" for e in edges), src_roles=SRC_ROLES, edges=edges))
    wjson(f'{RES}/menu/windows.json', dict(info=winfo, windows=[{k: v for k, v in w.items() if k != 'ids'} for w in wins]))
    json.dump([w['ids'] for w in wins], open(f'{RES}/menu/window_ids.json', 'w'))
    P('menu', len(edges), 'edges', sum(e['n_moves'] for e in edges), 'moves', len(strata), 'strata; windows', winfo)


def load_windows():
    return json.load(open(f'{RES}/menu/window_ids.json'))


def phase_smoke():
    import torch
    out = {}; t0 = time.time()
    arch, idx, m0 = incumbent(); edges = build_menu(arch)
    out['incumbent'] = dict(idx=idx, hash=F.arch_key(arch), bytes=m0, cap_bytes=F.budget_bytes(a.cap), n_edges=len(edges))
    out['plant_test'] = plant_test(); P('plant test', out['plant_test']['pass'])
    ev, tok = gpu_setup(); out['t_setup_s'] = time.time() - t0
    wins, winfo = build_windows(tok); out['windows'] = dict(info=winfo, fit=dict((k, v) for k, v in wins[0].items() if k != 'ids'),
                                                          eval0=dict((k, v) for k, v in wins[1].items() if k != 'ids'), n=len(wins))
    # teacher on one eval window (FP model before the first build)
    t1 = time.time(); lp = fwd_teacher(ev.model, wins[1]['ids']).cpu(); out['t_teacher_window_s'] = time.time() - t1
    # matched move pair: first edge whose stratum has >= 2 edges, and its permutation partner within the stratum
    by = collections.defaultdict(list)
    for e in edges: by[e['stratum']].append(e)
    e1 = next(e for e in edges if e['r'] == 'mlp.down_proj' and len(by[e['stratum']]) >= 2)
    e2 = next(x for x in by[e1['stratum']] if x['eid'] != e1['eid'])
    pair_info = []
    for e in (e1, e2):
        h, s2, t2, b = edge_endpoint(arch, e)
        pair_info.append(dict(eid=e['eid'], source=f"{e['r']}@{e['s']}", receiver=f"{e['tg']}_proj@{e['t']}", partners=dict(s2=s2, t2=t2),
                              stratum=e['stratum'], endpoint_hash=h, signature=dict(w=[arch['q']['w'][e['r']][e['s']], arch['q']['w'][e['r']][s2]],
                              kv=[kv_opts(arch, e['tg'])[e['t']], kv_opts(arch, e['tg'])[t2]]), **check_endpoint(arch, m0, b)))
    out['matched_pair'] = pair_info
    t1 = time.time(); mod = ev.sample(arch); mod.eval(); out['t_build_s'] = time.time() - t1
    ids = wins[0]['ids']
    t1 = time.time(); lg = fwd_scored(mod, ids); out['t_forward_s'] = time.time() - t1
    pair = torch.topk(lg, 2, -1).indices; base_m = margins(lg, pair)
    lg2 = fwd_scored(mod, ids); rep = (margins(lg2, pair) - base_m).abs()
    out['repeat_forward'] = dict(mean_abs=float(rep.mean()), max_abs=float(rep.max())); del lg2
    t1 = time.time()
    idt = trace_edge(mod, ev, arch, ids, base_m, pair, e1['r'], e1['s'], e1['tg'], e1['t'], zero=True)
    out['identity_patch'] = dict(**idt, pass_=bool(idt['score'] <= out['repeat_forward']['mean_abs'] + 1e-6))
    out['t_identity_s'] = time.time() - t1
    t1 = time.time(); r1 = trace_edge(mod, ev, arch, ids, base_m, pair, e1['r'], e1['s'], e1['tg'], e1['t']); out['t_edge_s'] = time.time() - t1
    r2 = trace_edge(mod, ev, arch, ids, base_m, pair, e2['r'], e2['s'], e2['tg'], e2['t'])
    out['intervention'] = [dict(eid=e1['eid'], **r1), dict(eid=e2['eid'], **r2)]
    # o_proj source too (other code path)
    e3 = next(e for e in edges if e['r'] == 'self_attn.o_proj')
    out['intervention_oproj'] = dict(eid=e3['eid'], **trace_edge(mod, ev, arch, ids, base_m, pair, e3['r'], e3['s'], e3['tg'], e3['t']))
    t1 = time.time(); lq = fwd_scored(mod, wins[1]['ids']).cpu(); j = jsd_tok(lq, lp)
    out['objective_window'] = dict(window=1, jsd_token_mean=float(j.mean()), n_tokens=int(j.numel()), t_s=time.time() - t1)
    out['peak_mem_gib'] = torch.cuda.max_memory_allocated() / 2 ** 30
    out['elapsed_s'] = time.time() - T0
    te = out['t_edge_s']; tb = out['t_build_s']; tf = out['t_forward_s']
    proj = dict(trace_gpu_h=(len(edges) * te + 8 * (tb + 120)) / 3600, objective_gpu_h=(17 * (tb + 16 * tf) + 16 * tf + 300) / 3600)
    proj['verdict_gpu_h_est'] = 2 * 1326 * 2.5 / 3600; proj['total_gpu_h'] = sum(proj.values()); proj['within_12'] = proj['total_gpu_h'] <= 12
    out['projection'] = proj
    out['checks'] = dict(plant=out['plant_test']['pass'], identity=out['identity_patch']['pass_'],
                         bytes_equal=all(p['bytes_equal'] for p in pair_info), counts_equal=all(p['counts_equal'] for p in pair_info),
                         cross_split_overlap_zero=winfo['cross_split_overlap'] == 0)
    out['pass'] = all(out['checks'].values())
    wjson(f'{RES}/smoke/smoke.json', out)
    P('SMOKE', 'PASS' if out['pass'] else 'FAIL', json.dumps(out['checks']), 'edge', round(te, 1), 's; projection', json.dumps(proj))


def phase_trace():
    import torch
    arch, idx, m0 = incumbent(); menu = json.load(open(f'{RES}/menu/menu.json')); edges = menu['edges']
    assert menu['incumbent_hash'] == F.arch_key(arch)
    mine = [e for e in edges if e['eid'] % a.nshard == a.shard]
    fo = f'{RES}/trace/shard_{a.shard:02d}_of_{a.nshard:02d}.jsonl'; os.makedirs(os.path.dirname(fo), exist_ok=True)
    done = {json.loads(x)['eid'] for x in open(fo)} if os.path.exists(fo) else set()
    ev, tok = gpu_setup(); mod = ev.sample(arch); mod.eval()
    ids = load_windows()[0]
    lg = fwd_scored(mod, ids); pair = torch.topk(lg, 2, -1).indices; base_m = margins(lg, pair)
    lg2 = fwd_scored(mod, ids); rep = float((margins(lg2, pair) - base_m).abs().mean()); del lg, lg2
    P(f'shard {a.shard}/{a.nshard}: {len(mine)} edges, {len(done)} done; repeat noise {rep:.3e}')
    with open(fo, 'a') as f:
        for n, e in enumerate(mine):
            if e['eid'] in done: continue
            t1 = time.time(); r = trace_edge(mod, ev, arch, ids, base_m, pair, e['r'], e['s'], e['tg'], e['t'])
            f.write(json.dumps(dict(eid=e['eid'], r=e['r'], s=e['s'], tg=e['tg'], t=e['t'], stratum=e['stratum'], repeat_noise=rep,
                                    t_s=time.time() - t1, **{k: v for k, v in r.items() if k != 'scale_used'})) + '\n'); f.flush()
            if n % 50 == 0: P(f'edge {n}/{len(mine)} score {r["score"]:.4f} t {time.time() - t1:.1f}s')
    P('trace shard done peak GiB', torch.cuda.max_memory_allocated() / 2 ** 30)


def phase_rank():
    import glob
    arch, idx, m0 = incumbent(); menu = json.load(open(f'{RES}/menu/menu.json')); edges = menu['edges']
    score = {}
    for f in sorted(glob.glob(f'{RES}/trace/shard_*.jsonl')):
        for x in open(f): r = json.loads(x); score[r['eid']] = r['score']
    miss = [e['eid'] for e in edges if e['eid'] not in score]
    assert not miss, f'{len(miss)} edges not traced'
    perm, ssz = permute_scores(edges, score)
    dep = pick(arch, edges, score); mat = pick(arch, edges, perm)
    stats = json.load(open(STATS)); hist = set()
    for ent in stats.get('archive', []) + stats.get('candidates', []):
        try: hist.add(F.arch_key(ent[0]))
        except Exception: pass
    s0 = {F.arch_key(json.loads(r['arch_json'])) for r in csv.DictReader(open(S0LE))}
    rows = []
    for arm, lst in (('dependency', dep), ('matched', mat)):
        for k, p in enumerate(lst):
            chk = check_endpoint(arch, m0, p['arch'])
            rows.append(dict(arm=arm, rank=k, name=f'{arm[:3]}{k}', archive_hit=p['arch_hash'] in hist, s0le_hit=p['arch_hash'] in s0, **chk,
                             **{q: v for q, v in p.items() if q != 'arch'}))
    endpoints = {'incumbent': dict(name='incumbent', arch=arch, arch_hash=F.arch_key(arch))}
    for arm, lst in (('dependency', dep), ('matched', mat)):
        for k, p in enumerate(lst): endpoints.setdefault(p['arch_hash'], dict(name=f'{arm[:3]}{k}', arch=p['arch'], arch_hash=p['arch_hash']))
    same_edges = len({p['eid'] for p in dep} & {p['eid'] for p in mat})
    sc = sorted(score.values())
    wjson(f'{RES}/rank/rank.json', dict(n_edges=len(edges), strata=len(ssz), fixed_point_edges=sum(perm[e['eid']] == score[e['eid']] for e in edges),
                                         score_quantiles={q: sc[int(q * (len(sc) - 1))] for q in (0, .1, .5, .9, .99, 1)}, picks=rows,
                                         shared_edges_between_arms=same_edges, n_distinct_endpoints=len(endpoints),
                                         all_bytes_equal=all(r['bytes_equal'] for r in rows), all_counts_equal=all(r['counts_equal'] for r in rows),
                                         hold=len(dep) < K_PICK or len(mat) < K_PICK))
    wjson(f'{RES}/rank/endpoints.json', list(endpoints.values()))
    P('rank: dep', [(r['name'], round(r['score'], 4)) for r in rows if r['arm'] == 'dependency'], 'matched', [(r['name'], round(r['score'], 4)) for r in rows if r['arm'] == 'matched'])


def phase_objective():
    import torch
    eps = json.load(open(f'{RES}/rank/endpoints.json')); wins = load_windows()[1:]
    ev, tok = gpu_setup()
    tdir = '/tmp/t13_teacher'; os.makedirs(tdir, exist_ok=True); tt = time.time()
    for k, ids in enumerate(wins): torch.save(fwd_teacher(ev.model, ids).to(torch.bfloat16).cpu(), f'{tdir}/w{k}.pt')
    P('teacher done', time.time() - tt)
    fo = f'{RES}/objective/objective.jsonl'; os.makedirs(os.path.dirname(fo), exist_ok=True)
    done = {json.loads(x)['arch_hash'] for x in open(fo)} if os.path.exists(fo) else set()
    with open(fo, 'a') as f:
        for e in eps:
            if e['arch_hash'] in done: continue
            t1 = time.time(); mod = ev.sample(e['arch']); mod.eval(); per = []
            for k, ids in enumerate(wins):
                lq = fwd_scored(mod, ids); lp = torch.load(f'{tdir}/w{k}.pt').cuda().float()
                per.append(float(jsd_tok(lq, lp).mean())); del lq, lp
            r = dict(name=e['name'], arch_hash=e['arch_hash'], bytes=F.memory(cfg, e['arch']), jsd_per_window=per, jsd=sum(per) / len(per), t_s=time.time() - t1)
            f.write(json.dumps(r) + '\n'); f.flush(); P('objective', e['name'], round(r['jsd'], 6), round(r['t_s']))
    for k in range(len(wins)): os.remove(f'{tdir}/w{k}.pt')


def phase_lock():
    rk = json.load(open(f'{RES}/rank/rank.json')); eps = {e['arch_hash']: e for e in json.load(open(f'{RES}/rank/endpoints.json'))}
    obj = {}
    for x in open(f'{RES}/objective/objective.jsonl'): r = json.loads(x); obj[r['arch_hash']] = r
    inc = next(e for e in eps.values() if e['name'] == 'incumbent')['arch_hash']
    lock = {}
    for arm in ('dependency', 'matched'):
        cands = [inc] + [p['arch_hash'] for p in rk['picks'] if p['arm'] == arm]
        best = min(cands, key=lambda h: (obj[h]['jsd'], h))
        lock[arm] = dict(arch_hash=best, name=eps[best]['name'], jsd=obj[best]['jsd'], candidates=[(eps[h]['name'], obj[h]['jsd']) for h in cands])
    lock['identical_picks'] = lock['dependency']['arch_hash'] == lock['matched']['arch_hash']
    lock['t_locked'] = time.strftime('%Y-%m-%dT%H:%M:%S'); lock['verdict_labels_read_before_lock'] = False
    wjson(f'{RES}/lock/lock.json', lock)
    cf = [dict(name=f'{arm}_pick', arch=eps[lock[arm]['arch_hash']]['arch']) for arm in ('dependency', 'matched')]
    if lock['identical_picks']: cf = cf[:1]
    wjson(f'{RES}/lock/cfgs.json', cf)
    P('LOCK', json.dumps({k: (v['name'], v['jsd']) if isinstance(v, dict) else v for k, v in lock.items()}))


def _helmet_load(UH, hdata, mm, task, S):
    import datasets
    from types import SimpleNamespace
    lk = UH.LENGTH_KEY[16384]; cat, shots, stop_nl, n_default, metric = UH.TASKS[task]; c = mm[task][lk]; name = task + c.get('name_postfix', '')
    args = SimpleNamespace(max_test_samples=S, shots=shots, seed=42)
    tf = os.path.join(UH.HELMET_DIR, c['test_files']) if c.get('test_files') else None
    df = os.path.join(UH.HELMET_DIR, c['demo_files']) if c.get('demo_files') else None
    random.seed(42); _map = datasets.Dataset.map
    datasets.Dataset.map = lambda self, *x, **kw: _map(self, *x, **{k: v for k, v in kw.items() if k != 'num_proc'})
    try: data = hdata.load_data(args, name, tf, df)
    finally: datasets.Dataset.map = _map
    return data, int(c['generation_max_length'])


def phase_panel():
    """fresh panel for one task: fresh keys (E-0022 step0) minus clusters and prompt hashes of E-0022 panel/panel2, ordered by
    sha256('E-0038-panel|' + key), first 221 found in the pool; json_kv shortfall from the seeded synthetic lookup generator (E-0013b)."""
    import re, uuid
    import utils.helmet as UH
    from transformers import AutoTokenizer
    FAMILY = {'kilt_nq': 'nq', 'kilt_triviaqa': 'triviaqa', 'kilt_hotpotqa': 'hotpotqa', 'json_kv': 'jsonkv', 'icl_banking77': 'banking77', 'icl_clinic150': 'clinic150'}
    def norm(s):
        s = str(s).lower(); s = re.sub(r'[^0-9a-z]+', ' ', s); return ' '.join(s.split())
    def item_key(task, it): return FAMILY[task] + '|' + norm(it.get('question', it.get('query', '')))
    task = a.task; tok = AutoTokenizer.from_pretrained(MP, use_fast=True)
    fresh = json.load(open(f'{E22}/step0/fresh/fresh_keys.json'))[task]
    prior_c, prior_h = set(), set()
    for pn in ('panel', 'panel2'):
        for x in open(f'{E22}/{pn}/panel_items.jsonl'):
            r = json.loads(x)
            if r['task'] == task: prior_c.add(r['cluster'])
        prior_h |= set(json.load(open(f'{E22}/{pn}/prompt_sha256.json')).values())
    keys = sorted([k for k in fresh if k not in prior_c], key=lambda k: hashlib.sha256(('E-0038-panel|' + k).encode()).hexdigest())
    hdata, mm = UH.load_helmet(UH.HELMET_DIR)
    data, gen = _helmet_load(UH, hdata, mm, task, 10 ** 9)
    first = {}
    for it in data['data']:
        k = item_key(task, it)
        if k not in first: first[k] = dict(it)
    def phash(item, d): return hashlib.sha256(UH._tokenize(dict(item), d, tok, 16384, gen).input_ids.numpy().tobytes()).hexdigest()
    rows, n_hash_excl = [], 0
    for k in keys:
        if len(rows) == M_PANEL: break
        if k not in first: continue
        h = phash(first[k], data)
        if h in prior_h: n_hash_excl += 1; continue
        rows.append(dict(task=task, rank=len(rows), cluster=k, item=first[k], source='fresh_pool', input_sha256=h))
    rep = dict(task=task, n_fresh=len(fresh), n_prior_clusters=len(prior_c), n_candidates=len(keys), n_hash_excluded=n_hash_excl, n_from_pool=len(rows))
    if len(rows) < M_PANEL and task == 'json_kv':
        need = M_PANEL - len(rows); kvsrc = os.path.join(UH.HELMET_DIR, mm['json_kv'][UH.LENGTH_KEY[16384]]['test_files'])
        src_rows = [json.loads(x) for x in open(kvsrc)]; rng = random.Random(JSONKV_SEED); DEP = sorted({r['depth'] for r in src_rows}); NKV = src_rows[0]['num_kvs']
        def u(): return str(uuid.UUID(int=rng.getrandbits(128), version=4))
        raw = []
        for j in range(need):
            kv = {}
            while len(kv) < NKV:
                k = u()
                if k not in kv: kv[k] = u()
            ks = list(kv); dep = DEP[j % len(DEP)]; qi = min(int(round(dep * NKV)), NKV - 1); q = ks[qi]
            demo = rng.sample([k for k in ks if k != q], 5)
            raw.append(dict(context='JSON data:\n' + json.dumps(kv, indent=4), demos=[[k, kv[k]] for k in demo], question=q, answer=kv[q], depth=dep, num_kvs=NKV))
        rawp = f'{RES}/panel/jsonkv_regen_raw.jsonl'
        with open(rawp, 'w') as f:
            for r in raw: f.write(json.dumps(r) + '\n')
        dk = hdata.load_json_kv(rawp, UH.TASKS['json_kv'][1], None, 42)
        src_keys = {item_key('json_kv', r) for r in src_rows}
        for it in dk['data']:
            it = dict(it); k = item_key('json_kv', it); h = phash(it, dk)
            assert k not in src_keys and k not in prior_c and h not in prior_h
            rows.append(dict(task=task, rank=len(rows), cluster=k, item=it, source=f'regenerated_seed{JSONKV_SEED}', input_sha256=h))
        rep['n_regenerated'] = need
    rep['n_final'] = len(rows); rep['hold'] = len(rows) < M_PANEL
    rep['distinct_clusters'] = len({r['cluster'] for r in rows}); rep['distinct_hashes'] = len({r['input_sha256'] for r in rows})
    rep['overlap_prior_clusters'] = sum(r['cluster'] in prior_c for r in rows); rep['overlap_prior_hashes'] = sum(r['input_sha256'] in prior_h for r in rows)
    os.makedirs(f'{RES}/panel', exist_ok=True)
    with open(f'{RES}/panel/part_{task}.jsonl', 'w') as f:
        for r in rows: f.write(json.dumps(r, default=str) + '\n')
    wjson(f'{RES}/panel/part_{task}.json', rep); P('panel', json.dumps(rep))


def phase_lockpanel():
    rows, reps = [], {}
    for t in TASKS:
        reps[t] = json.load(open(f'{RES}/panel/part_{t}.json')); rows += [json.loads(x) for x in open(f'{RES}/panel/part_{t}.jsonl')]
    with open(f'{RES}/panel/panel_items.jsonl', 'w') as f:
        for r in rows: f.write(json.dumps({k: v for k, v in r.items() if k != 'input_sha256'}, default=str) + '\n')
    json.dump({f"{r['task']}|{r['cluster']}": r['input_sha256'] for r in rows}, open(f'{RES}/panel/prompt_sha256.json', 'w'), indent=0)
    wjson(f'{RES}/panel/panel.json', dict(parts=reps, n=len(rows), sha256=sha_file(f'{RES}/panel/panel_items.jsonl'),
                                          hold=any(v['hold'] for v in reps.values()), disjoint=all(v['overlap_prior_clusters'] == 0 and v['overlap_prior_hashes'] == 0 for v in reps.values())))
    P('panel locked', len(rows))


def phase_analyze():
    import numpy as np
    lock = json.load(open(f'{RES}/lock/lock.json'))
    panel = [json.loads(x) for x in open(f'{RES}/panel/panel_items.jsonl')]
    keys = [(r['task'], r['cluster']) for r in panel]
    def load(n):
        d = {}
        for root, _, fs in sorted(os.walk(f'{RES}/verdict')):
            for f in sorted(fs):
                if f.startswith(n) and f.endswith('.jsonl'):
                    for x in open(os.path.join(root, f)): r = json.loads(x); d[(r['task'], r['cluster'])] = r
        return d
    D = load('dependency_pick'); M = D if lock['identical_picks'] else load('matched_pick')
    miss = [k for k in keys if k not in D or k not in M]; assert not miss, f'{len(miss)} panel items without output'
    rng = np.random.default_rng(a.seed); B = 10000
    diff = {t: np.array([100 * (D[k]['score'] - M[k]['score']) for k in keys if k[0] == t]) for t in TASKS}
    pt = {t: float(diff[t].mean()) for t in TASKS}; macro = float(np.mean(list(pt.values())))
    if lock['identical_picks']: lo = hi = 0.0; boots = None
    else:
        boots = np.zeros(B)
        for t in TASKS:
            x = diff[t]; boots += x[rng.integers(0, len(x), (B, len(x)))].mean(1) / len(TASKS)
        lo, hi = float(np.quantile(boots, 0.05)), float(np.quantile(boots, 0.95))
    pertask = {}
    for t in TASKS:
        kk = [k for k in keys if k[0] == t]
        dsc = np.array([D[k]['score'] for k in kk]); msc = np.array([M[k]['score'] for k in kk])
        if boots is not None:
            x = diff[t]; bt = x[rng.integers(0, len(x), (B, len(x)))].mean(1); tl, th = float(np.quantile(bt, .05)), float(np.quantile(bt, .95))
        else: tl = th = 0.0
        disc = [k for k in kk if D[k]['gen_ids'] != M[k]['gen_ids']]
        def first_div(k):
            g1, g2 = D[k]['gen_ids'], M[k]['gen_ids']
            return next((i for i in range(min(len(g1), len(g2))) if g1[i] != g2[i]), min(len(g1), len(g2)))
        pertask[t] = dict(n=len(kk), dependency_pct=100 * float(dsc.mean()), matched_pct=100 * float(msc.mean()), delta_pp=pt[t], delta_lower_pp=tl, delta_upper_pp=th,
                          dep_gen_tokens_mean=float(np.mean([D[k]['generated_tokens'] for k in kk])), mat_gen_tokens_mean=float(np.mean([M[k]['generated_tokens'] for k in kk])),
                          dep_hit_max=int(sum(D[k]['hit_max'] for k in kk)), mat_hit_max=int(sum(M[k]['hit_max'] for k in kk)),
                          n_output_differs=len(disc), n_score_differs=int((dsc != msc).sum()),
                          first_divergence_index_hist=dict(collections.Counter(min(first_div(k), 5) for k in disc)),
                          first_token_differs=sum(D[k]['gen_ids'][:1] != M[k]['gen_ids'][:1] for k in disc))
    # first-token logits of the two competing tokens where the very first token differs (shared prefix = the prompt)
    ftok = []
    for k in keys:
        g1, g2 = D[k]['gen_ids'], M[k]['gen_ids']
        if g1[:1] and g2[:1] and g1[0] != g2[0]:
            def lg(r, tid):
                return r['top20_logits'][r['top20_ids'].index(tid)] if tid in r['top20_ids'] else None
            ftok.append(dict(task=k[0], cluster=k[1], dep_token=g1[0], mat_token=g2[0], dep_logits=[lg(D[k], g1[0]), lg(D[k], g2[0])],
                             mat_logits=[lg(M[k], g1[0]), lg(M[k], g2[0])], dep_score=D[k]['score'], mat_score=M[k]['score']))
    out = dict(identical_picks=lock['identical_picks'], macro_delta_pp=macro, macro_delta_lower_pp=lo, macro_delta_upper_pp=hi, B=B, seed=a.seed,
               win=lo > 2, kill=hi < 2, per_task=pertask, first_token_divergences=ftok, n_items=len(keys))
    wjson(f'{RES}/analysis/bounds.json', out)
    wjson(f'{RES}/metrics.json', {'macro_delta_lower_pp': {'dependency_vs_matched': [lo]}, 'macro_delta_upper_pp': {'dependency_vs_matched': [hi]},
                                   'macro_delta_pp': {'dependency_vs_matched': [macro]}})
    with open(f'{RES}/per_unit.jsonl', 'w') as f:
        for k in keys:
            for met in ('macro_delta_lower_pp', 'macro_delta_upper_pp'):
                f.write(json.dumps(dict(metric=met, group='dependency_vs_matched', unit=f'{k[0]}|{k[1]}', task=k[0], split='eval',
                                        value=100 * (D[k]['score'] - M[k]['score']), dependency=D[k]['score'], matched=M[k]['score'])) + '\n')
    P('ANALYZE macro', round(macro, 3), 'bounds', round(lo, 3), round(hi, 3), 'win', lo > 2, 'kill', hi < 2)


if __name__ == '__main__':
    os.makedirs(RES, exist_ok=True)
    if a.smoke: phase_smoke()
    else: dict(menu=phase_menu, trace=phase_trace, rank=phase_rank, objective=phase_objective, lock=phase_lock, panel=phase_panel,
               lockpanel=phase_lockpanel, analyze=phase_analyze)[a.phase]()
