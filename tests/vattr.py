"""What is the content in the ThinK-dropped V channels used for? (PROJECT.md 11-09 12:4x; the registered next step after tests/vdrift.py
came back NOT CONFIRMED: the dropped share of read energy is not larger on RULER.)  FP16 model, analysis only, no search use.

Per sequence: prefill the prompt (the selection: ThinK's V score from the last 32 prompt queries, k = 32 lowest channels per KV head,
as model/KIVICache.py), then read the answer span against the cache (gov_report: the 512 answer tokens teacher-forced; RULER 16K: the
FP16 greedy answer teacher-forced). For each layer l alone, the dropped channels of the cached prompt values are removed (sink 8 and the
newest 128 prompt tokens stay whole, as the cache keeps them) and, at every answer position:
  T_l  total effect  = KL(FP16 || model with layer l's dropped channels removed)                      (the real downstream model)
  D_l  direct effect = KL(FP16 || FP16 logits minus the unembedded o_proj(removed output), final norm frozen)   (straight to logits)
Rows: {label, P, A, T: [L], D: [L], T0: the same re-read with nothing removed (floor), H0: teacher entropy mean}.

Usage: python tests/vattr.py <model_path> <model_name> <plan json (protocol)> <out jsonl> [ruler nsample=25] [ruler length=16384] [k=32] [mode attr|path] [fisher.json]

mode path (PROJECT.md 11-09 15:5x, the registered next step after R2 NO): how the removal travels and what the search value S sees of it.
For each layer l alone, three passes over the answer reads:  V(l) = layer l's dropped V channels removed;  Vq(l) = the same with every
later layer's queries frozen to FP16 (routing can only change through the answer tokens' own keys);  K(l) = layer l's ThinK-dropped K
channels removed (mean q_tail^2 * mean k^2, as KIVICache).  Each gives T (answer KL to FP16) and, for V(l) and K(l), S = sum over layers
>= l and heads of F_h * routing JSD to FP16 at the answer queries (the adopted search value's own form, F from fisher.json).
Rows: {label, P, A, TV, TVq, TK, SV, SK: [L], H0}.

mode bw (PROJECT.md 11-09 17:1x): can a LOCAL price of each layer's own write track the real damage across depth, where S fails?
One FP16 read with a zero additive leaf on every layer's attention write (o_proj output); for each layer l the local write error of
the same removals, dV_l = o_proj(o with l's dropped V removed - o), dK_l likewise for K; Fisher draws y ~ FP16 at every answer position
(8 draws), g_l = d log p(y) / d write_l. Directional form BdX(l) = 1/2 mean_draws (sum_t g_l,t . dX_l,t)^2 / A (exact second order along
the error); isotropic form BiX(l) = 1/2 sum_t (mean_draws |g_l,t|^2 / d) |dX_l,t|^2 / A (HAWQ-V2 style trace form).
Rows: {label, P, A, BdV, BdK, BiV, BiK: [L]}.

mode pathb (PROJECT.md 11-09 19:2x, metric B after the channel-choice check failed): the path passes for V(l) and K(l) again, plus the
CONTENT part of every later head's read with routing held at FP16, dOc = sum_j a_fp,j (v'_j - v_j), converted to routing units by the
Cauchy-Schwarz bound ||sum_j da_j (v_j - o)||^2 <= chi2(a'||a) Var_a(v) ~ 8 JSD Var_a(v):  C_h = sum_q ||dOc_q||^2 / (8 sum_q Var_a(v)_q)
(the smallest routing JSD that could cause the same read error). B = S + sum F_h C_h. Rows: {label, P, A, TV, TK, SV, SK, CV, CK: [L], H0}.
mode patht (11-09 21:3x, metric T: B's small-change step fails for peaked heads, Qwen2.5 C = 1e4 x S): the same rows with C_h = mean over
queries of the exact smallest routing change that moves the read as far (exponential tilt along dOc, utils/route_metric.tilt_jsd).

mode acc (PROJECT.md 11-09 17:3x, analysis only): RULER accuracy when ONE layer's ThinK-dropped V channels (k, e.g. 64 as the
deployed configs drop) are removed during generation (prompt cache only; sink 8 and newest 128 kept), FP16 otherwise. Arg 9 = comma list
of layers (-1 = nothing removed). Out: <out>.L<l>.<task>.json and per-example .ex.jsonl."""
import json, os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SINK, RES = 8, 128
ST = {'mode': None, 'k': 32, 'M': {}, 'MK': {}, 'E': 0, 'abl': None, 'dh': {}, 'oproj': {}, 'pp': None, 'qfp': {}, 'kfp': {}, 'Ah': {}, 'A': 0,
      'vfp': {}, 'Ch': {}, 'cont': False}


def drop_mask(q, k, v, sc, kk):
    """ThinK's V selection (KIVICache._think_value_pruner_attention_driven): last 32 queries, no mask, group mean; True = dropped."""
    nh, nkv, D = q.shape[1], k.shape[1], q.shape[-1]; g = nh // nkv
    qt = q[0, :, -32:].float(); ke = k[0].float().repeat_interleave(g, 0); ve = v[0].float().repeat_interleave(g, 0)
    a = ((qt @ ke.transpose(-1, -2)) * sc).softmax(-1)
    s = (a @ ve).pow(2).sum(1).view(nkv, g, D).mean(1)                 # (n_kv, D)
    idx = s.topk(kk, -1, largest=False).indices
    return torch.zeros_like(s, dtype=torch.bool).scatter_(-1, idx, True)


def drop_mask_k(q, k, kk):
    """ThinK's K selection (KIVICache._think_key_pruner_query_driven): mean q_tail^2 (group mean) * mean k^2; True = dropped."""
    nh, nkv, D = q.shape[1], k.shape[1], q.shape[-1]
    s = q[0, :, -32:].float().pow(2).mean(1).view(nkv, nh // nkv, D).mean(1) * k[0].float().pow(2).mean(1)
    idx = s.topk(kk, -1, largest=False).indices
    return torch.zeros_like(s, dtype=torch.bool).scatter_(-1, idx, True)


def removed_k(k, l):
    m = ST['MK'][l]; k2 = k.clone(); E = ST['E']
    k2[0, :, SINK:E, :] = k2[0, :, SINK:E, :] * (~m)[:, None, :].to(k.dtype)
    return k2


def route_jsd(q, k, qt, kt, sc):
    """per-head JSD between the answer queries' attention (q, k) and FP16's (qt, kt), causal over the answer part, mean over queries."""
    A, T = q.shape[2], k.shape[2]; g = q.shape[1] // k.shape[1]
    allow = torch.arange(T, device=q.device)[None] <= (T - A + torch.arange(A, device=q.device))[:, None]
    def pr(qq, kk_):
        s_ = (qq[0].float() @ kk_[0].float().repeat_interleave(g, 0).transpose(-1, -2)) * sc
        return s_.masked_fill(~allow[None], float('-inf')).log_softmax(-1)
    lp, lt = pr(q, k), pr(qt, kt); lm = torch.logaddexp(lp, lt) - np.log(2.0)
    j = 0.5 * (torch.where(lp > -float('inf'), lp.exp() * (lp - lm), 0.0).sum(-1) + torch.where(lt > -float('inf'), lt.exp() * (lt - lm), 0.0).sum(-1))
    return j.mean(-1)                                                    # (n_h,)


def content(q, kt, v, vt, sc):
    """per-head C_h: FP16 routing (q, kt) applied to the value change v - vt, over the routing-equivalent bound 8 Var_a(v)."""
    A, T = q.shape[2], kt.shape[2]; g = q.shape[1] // kt.shape[1]
    allow = torch.arange(T, device=q.device)[None] <= (T - A + torch.arange(A, device=q.device))[:, None]
    s_ = (q[0].float() @ kt[0].float().repeat_interleave(g, 0).transpose(-1, -2)) * sc
    a = s_.masked_fill(~allow[None], float('-inf')).softmax(-1)                    # (h, A, T)
    vf = vt[0].float().repeat_interleave(g, 0); dv = v[0].float().repeat_interleave(g, 0) - vf
    num = (a @ dv).pow(2).sum(-1).sum(-1)
    var = ((a @ vf.pow(2)).sum(-1) - (a @ vf).pow(2).sum(-1)).sum(-1)
    return num / (8.0 * var)                                                        # (n_h,)


def content_tilt(q, kt, v, vt, sc, ch=128):
    """per-head metric-T content term: mean over queries of the smallest routing JSD that moves the read as far as the content error
    (utils/route_metric.tilt_jsd, exact, bounded by ln 2), FP16 routing (q, kt); queries in chunks of ch."""
    from utils.route_metric import tilt_jsd
    A, T = q.shape[2], kt.shape[2]; g = q.shape[1] // kt.shape[1]
    vf = vt[0].float().repeat_interleave(g, 0); dv = v[0].float().repeat_interleave(g, 0) - vf; ke = kt[0].float().repeat_interleave(g, 0)
    out = []
    for i in range(0, A, ch):
        r = torch.arange(i, min(A, i + ch), device=q.device)
        allow = torch.arange(T, device=q.device)[None] <= (T - A + r)[:, None]
        lpt = ((q[0, :, r].float() @ ke.transpose(-1, -2)) * sc).masked_fill(~allow[None], float('-inf')).log_softmax(-1)
        out.append(tilt_jsd(lpt, vf, lpt.exp() @ dv))
    return torch.cat(out, 1).mean(-1)                                               # (n_h,)


def removed_v(v, l):
    m = ST['M'][l]; v2 = v.clone(); E = ST['E']
    v2[0, :, SINK:E, :] = v2[0, :, SINK:E, :] * (~m)[:, None, :].to(v.dtype)
    return v2


def patched(f):
    def g(mod, q, k, v, mask, *a, **kw):
        l = mod.layer_idx; mode = ST['mode']
        if mode == 'prefill' and q.shape[2] == k.shape[2]:
            sc = kw.get('scaling', getattr(mod, 'scaling', q.shape[-1] ** -0.5))
            with torch.no_grad():
                ST['M'][l] = drop_mask(q, k, v, sc, ST['k']); ST['MK'][l] = drop_mask_k(q, k, ST['k'])
        if mode == 'gen' and ST['abl'] == l:
            if q.shape[2] == k.shape[2]:
                sc = kw.get('scaling', getattr(mod, 'scaling', q.shape[-1] ** -0.5))
                ST['M'][l] = drop_mask(q, k, v, sc, ST['k']); ST['E'] = max(SINK, k.shape[2] - RES)
            elif l in ST['M']:
                return f(mod, q, k, removed_v(v, l), mask, *a, **kw)
        if mode == 'abl' and ST['abl'] == l:
            return f(mod, q, k, removed_v(v, l), mask, *a, **kw)
        if mode == 'bwfp':                                                # bw mode: the local write error of each removal at this layer
            with torch.no_grad():
                o0, _ = f(mod, q, k, v, mask, *a, **kw)
                for kx, (k2, v2) in (('V', (k, removed_v(v, l))), ('K', (removed_k(k, l), v))):
                    o2, _ = f(mod, q, k2, v2, mask, *a, **kw)
                    ST.setdefault('d' + kx, {})[l] = ST['oproj'][l]((o2 - o0).reshape(*o0.shape[:2], -1))[0].float()
        if mode == 'pfp':                                                 # path mode, FP16 read: keep the answer queries / keys
            ST['qfp'][l] = q.detach().clone(); ST['kfp'][l] = k[:, :, -q.shape[2]:].detach().clone()
            if ST['cont']:
                ST['vfp'][l] = v.detach().clone()
        if mode == 'pabl':
            kind, src, qf = ST['pp']; k0 = k
            if l == src:
                k, v = (removed_k(k, l), v) if kind == 'K' else (k, removed_v(v, l))
            if qf and l > src:
                q = ST['qfp'][l]
            if not qf and l >= src:
                sc = kw.get('scaling', getattr(mod, 'scaling', q.shape[-1] ** -0.5))
                with torch.no_grad():
                    kt = torch.cat([k0[:, :, :-q.shape[2]], ST['kfp'][l]], 2)   # FP16 keys: the unremoved prompt keys + FP16's answer keys
                    ST['Ah'][l] = route_jsd(q, k, ST['qfp'][l], kt, sc)
                    if ST['cont']:
                        ST['Ch'][l] = (content_tilt if ST['cont'] == 'tilt' else content)(ST['qfp'][l], kt, v, ST['vfp'][l], sc)
        o, w = f(mod, q, k, v, mask, *a, **kw)
        if mode == 'fp':
            with torch.no_grad():
                om, _ = f(mod, q, k, removed_v(v, l), mask, *a, **kw)
                d = (o - om)                                              # (B, A, h, d): the removed part of each head output
                ST['dh'][l] = ST['oproj'][l](d.reshape(*d.shape[:2], -1))[0]   # its residual-stream write (A, hidden)
        return o, w
    g._vattr = True
    return g


def analyse(model, x, P, label, rows):
    """x (1, N); prompt = x[:, :P]; answer reads = x[:, P-1 : N-1] (A positions) against the cache of x[:, :P-1]."""
    A = x.shape[1] - P
    if A < 1:
        return
    nl = model.config.num_hidden_layers; ST['E'] = max(SINK, P - 1 - RES)
    cap = {}
    hk = model.model.norm.register_forward_pre_hook(lambda m, a_: cap.__setitem__('h', a_[0][0].float()))
    try:
        with torch.no_grad():
            ST['mode'] = 'prefill'; pkv = model(x[:, :P - 1], use_cache=True).past_key_values
            rd = x[:, P - 1:P - 1 + A]
            ST['mode'] = 'fp'; z0 = model(rd, past_key_values=pkv, use_cache=True).logits[0].float()
            lp0 = z0.log_softmax(-1); p0 = lp0.exp(); H0 = float(-(p0 * lp0).sum(-1).mean())
            h = cap['h']; nrm = model.model.norm; eps = getattr(nrm, 'variance_epsilon', getattr(nrm, 'eps', 1e-6))
            r = torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps); gam = nrm.weight.float(); W = model.lm_head.weight
            D = []
            for l in range(nl):
                dz = ((ST['dh'][l].float() * r * gam).to(W.dtype) @ W.T).float()
                D.append(float((p0 * (lp0 - (z0 - dz).log_softmax(-1))).sum(-1).mean()))
            ST['dh'].clear(); T = []
            pkv.crop(P - 1); assert pkv.get_seq_length() == P - 1, (pkv.get_seq_length(), P)
            ST['mode'] = None; z = model(rd, past_key_values=pkv, use_cache=True).logits[0].float()   # floor: the same re-read, nothing removed
            T0 = float((p0 * (lp0 - z.log_softmax(-1))).sum(-1).mean())
            for l in range(nl):
                pkv.crop(P - 1); ST['mode'] = 'abl'; ST['abl'] = l
                z = model(rd, past_key_values=pkv, use_cache=True).logits[0].float()
                T.append(float((p0 * (lp0 - z.log_softmax(-1))).sum(-1).mean()))
    finally:
        hk.remove(); ST['mode'] = None; ST['abl'] = None; ST['M'].clear(); ST['dh'].clear()
    rows.append({'label': label, 'P': int(P), 'A': int(A), 'T': [round(t, 7) for t in T], 'D': [round(d, 7) for d in D], 'T0': round(T0, 8), 'H0': round(H0, 5)})
    torch.cuda.empty_cache()


def analyse_path(model, x, P, label, rows):
    A = x.shape[1] - P
    if A < 1:
        return
    nl = model.config.num_hidden_layers; ST['E'] = max(SINK, P - 1 - RES); F = ST['F']
    cont = ST['cont']
    out = {'TV': [], 'TK': [], 'SV': [], 'SK': [], 'CV': [], 'CK': []} if cont else {'TV': [], 'TVq': [], 'TK': [], 'SV': [], 'SK': []}
    try:
        with torch.no_grad():
            ST['mode'] = 'prefill'; pkv = model(x[:, :P - 1], use_cache=True).past_key_values
            rd = x[:, P - 1:P - 1 + A]
            ST['mode'] = 'pfp'; z0 = model(rd, past_key_values=pkv, use_cache=True).logits[0].float()
            lp0 = z0.log_softmax(-1); p0 = lp0.exp(); H0 = float(-(p0 * lp0).sum(-1).mean())
            def run(kind, src, qf):
                pkv.crop(P - 1); ST['mode'] = 'pabl'; ST['pp'] = (kind, src, qf); ST['Ah'].clear(); ST['Ch'].clear()
                z = model(rd, past_key_values=pkv, use_cache=True).logits[0].float()
                T = float((p0 * (lp0 - z.log_softmax(-1))).sum(-1).mean())
                S = None if qf else float(sum((F[m] * ST['Ah'][m].double().cpu().numpy()).sum() for m in ST['Ah']))
                C = float(sum((F[m] * ST['Ch'][m].double().cpu().numpy()).sum() for m in ST['Ch'])) if cont and not qf else None
                return T, S, C
            for l in range(nl):
                T, S, C = run('V', l, False); out['TV'].append(round(T, 8)); out['SV'].append(round(S, 6))
                if cont:
                    out['CV'].append(round(C, 6))
                else:
                    T, _, _ = run('V', l, True); out['TVq'].append(round(T, 8))
                T, S, C = run('K', l, False); out['TK'].append(round(T, 8)); out['SK'].append(round(S, 6))
                if cont:
                    out['CK'].append(round(C, 6))
    finally:
        ST['mode'] = None; ST['pp'] = None; ST['M'].clear(); ST['MK'].clear(); ST['qfp'].clear(); ST['kfp'].clear(); ST['Ah'].clear()
        ST['vfp'].clear(); ST['Ch'].clear()
    rows.append({'label': label, 'P': int(P), 'A': int(A), **out, 'H0': round(H0, 5)})
    torch.cuda.empty_cache()


def analyse_bw(model, x, P, label, rows, draws=8):
    A = x.shape[1] - P
    if A < 1:
        return
    nl = model.config.num_hidden_layers; ST['E'] = max(SINK, P - 1 - RES); Z = {}; hs = []
    def hk(l):
        def h(mod, a_, o):
            if ST['mode'] == 'bwfp':
                Z[l] = torch.zeros_like(o, dtype=torch.float32, requires_grad=True); return o + Z[l].to(o.dtype)
        return h
    for l in range(nl):
        hs.append(ST['oproj'][l].register_forward_hook(hk(l)))
    out = {'BdV': [], 'BdK': [], 'BiV': [], 'BiK': []}
    try:
        with torch.no_grad():
            ST['mode'] = 'prefill'; pkv = model(x[:, :P - 1], use_cache=True).past_key_values
        rd = x[:, P - 1:P - 1 + A]; ST['mode'] = 'bwfp'
        with torch.enable_grad():
            lp = model(rd, past_key_values=pkv, use_cache=True).logits[0].float().log_softmax(-1)
            ST['mode'] = None; p0 = lp.detach().exp(); dir_ = {k: np.zeros(nl) for k in ('V', 'K')}; gn = [0.0] * nl
            for _ in range(draws):
                y = torch.multinomial(p0, 1)
                gs = torch.autograd.grad(lp.gather(1, y).sum(), [Z[l] for l in range(nl)], retain_graph=True)
                for l, g in enumerate(gs):
                    g = g[0]
                    for kx in ('V', 'K'):
                        dir_[kx][l] += float((g * ST['d' + kx][l]).sum()) ** 2 / draws
                    gn[l] = gn[l] + g.pow(2).sum(-1) / draws
        d = gs[0].shape[-1]
        for kx in ('V', 'K'):
            out['Bd' + kx] = [round(0.5 * dir_[kx][l] / A, 9) for l in range(nl)]
            out['Bi' + kx] = [round(float(0.5 * (gn[l] / d * ST['d' + kx][l].pow(2).sum(-1)).sum() / A), 9) for l in range(nl)]
    finally:
        for h in hs:
            h.remove()
        ST['mode'] = None; ST['M'].clear(); ST['MK'].clear(); ST.pop('dV', None); ST.pop('dK', None); Z.clear()
    rows.append({'label': label, 'P': int(P), 'A': int(A), **out})
    torch.cuda.empty_cache()


def main(model_path, model_name, plan_p, out, nsample=25, length=16384, kk=32, mode='attr', fisher=''):
    from transformers import AutoModelForCausalLM
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS as T_
    from utils.data import get_loader, get_tokenizer
    from utils.ruler import eval_ruler
    P_ = json.load(open(plan_p))['protocol']; mid = f'{model_path}/{model_name}'; ST['k'] = int(kk)
    model = AutoModelForCausalLM.from_pretrained(mid, torch_dtype=torch.bfloat16, device_map={'': 0}, attn_implementation='sdpa').eval()
    T_['sdpa'] = patched(T_['sdpa'])
    for i, lay in enumerate(model.model.layers):
        ST['oproj'][i] = lay.self_attn.o_proj
    if mode in ('pathb', 'patht'):
        ST['cont'] = 'tilt' if mode == 'patht' else True; mode = 'path'
    if mode == 'path':
        ST['F'] = np.array(json.load(open(fisher))['F'], dtype=np.float64); assert ST['F'].shape[0] == model.config.num_hidden_layers
    if mode == 'acc':
        tasks = ['niah_single_1', 'niah_single_2', 'niah_single_3', 'niah_multikey_1', 'niah_multikey_2', 'niah_multikey_3', 'niah_multivalue',
                 'niah_multiquery', 'ruler_vt', 'ruler_cwe', 'ruler_fwe', 'ruler_qa_squad', 'ruler_qa_hotpot']
        for l in [int(x) for x in fisher.split(',')]:
            ST['mode'] = 'gen'; ST['abl'] = l; ST['M'].clear()
            for t in tasks:
                if os.path.exists(f'{out}.L{l}.{t}.json'):
                    continue
                r = eval_ruler(model, tokenizer=get_tokenizer(mid), model_id=mid, tasks=[t], yaml_path='utils/ruler_utils', length=[int(length)],
                               nsample=int(nsample), seed=0, gen_toks=128, result_path=f'{out}.L{l}.{t}.json', per_example_path=f'{out}.L{l}.{t}.ex.jsonl', topk_logits=0)
                print(f'[vattr acc] layer {l} {t}: {r}', flush=True)
        return
    an = {'path': analyse_path, 'bw': analyse_bw}.get(mode, analyse)
    if mode == 'bw':
        for p_ in model.parameters():
            p_.requires_grad_(False)
    rows = []; os.makedirs(os.path.dirname(out) or '.', exist_ok=True)

    def dump():
        with open(out, 'w') as fo:
            for row in rows:
                fo.write(json.dumps(row) + '\n')
    ld = get_loader(P_['dataset'], model=mid, n_sample=P_['n_sample'], train=True, seed=0, seqlen=P_['seqlen'], min_seqlen=P_['min_seqlen'],
                    answer_tokens=P_['last_tokens'])
    W = int(P_['last_tokens'])
    for i in P_['doc_ids']:
        x = ld.dataset[i][0]; x = (x if x.dim() == 2 else x[None]).to(model.device)
        an(model, x, x.shape[1] - W, f'gov:{i}', rows)
    dump(); print(f'[vattr] {len(rows)} documents', flush=True)
    gen0 = model.generate
    cur = {'t': None}

    def gen(*a, **kw):
        o = gen0(*a, **kw)
        seq = o if torch.is_tensor(o) else o.sequences
        ids = kw['input_ids']; P = ids.shape[1]; s = seq[:1]
        eos = set(model.generation_config.eos_token_id if isinstance(model.generation_config.eos_token_id, (list, tuple)) else [model.generation_config.eos_token_id])
        n = s.shape[1]
        while n > P and int(s[0, n - 1]) in eos:      # the answer without its turn-end token(s)
            n -= 1
        with torch.inference_mode(False):     # eval_ruler generates under inference_mode; the bw mode needs autograd on normal tensors
            an(model, s[:, :n].clone(), P, f'ruler:{cur["t"]}', rows)
        return o
    model.generate = gen
    tasks = ['niah_single_1', 'niah_single_2', 'niah_single_3', 'niah_multikey_1', 'niah_multikey_2', 'niah_multikey_3', 'niah_multivalue',
             'niah_multiquery', 'ruler_vt', 'ruler_cwe', 'ruler_fwe', 'ruler_qa_squad', 'ruler_qa_hotpot']
    for t in tasks:
        cur['t'] = t
        r = eval_ruler(model, tokenizer=get_tokenizer(mid), model_id=mid, tasks=[t], yaml_path='utils/ruler_utils', length=[int(length)],
                       nsample=int(nsample), seed=0, gen_toks=128, result_path=f'{out}.ruler_{t}.json', per_example_path='', topk_logits=0)
        dump(); print(f'[vattr] {t}: {r} ({len(rows)} rows)', flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:5], *[int(x) for x in sys.argv[5:8]], *sys.argv[8:10])
