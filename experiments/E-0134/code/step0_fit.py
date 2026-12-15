"""E-0134 p1 step 0a: fit a rank-r fixed-basis GDN recurrence and verify it against the dense GDN recurrence (HF tf5 model, W4 bf16 weights).
Non-benchmark text = BrowseComp-Plus corpus docs (web pages, not MATH). Fit docs and validation docs are disjoint.
Serving-like split: first P tokens = "prompt" (dense state, as vLLM's chunked prefill), state projected C = U^T S at P, tokens >= P run the reduced recurrence
  C <- a (C - beta p (p^T C)) + beta p v^T, o = z^T C   (p = U^T k, z = U^T q; k, q l2-normed, q scaled K^-0.5).
Arms: PCA = top-r eigvecs of the state covariance E[S S^T] (SPARE-style state PCA); FIT = U = orth(Sigma_s^{1/2} V_r), V_r top-r eigvecs of
  Sigma_s^{1/2} Sigma_q Sigma_s^{1/2} (read-weighted: directions of state space that queries actually read).
Outputs: per rank/arm open-loop state + output rel error (dense-driven inputs), closed-loop NLL on tokens >= P (reduced recurrence feeds later layers)."""
import os, sys, json, time, math
import numpy as np, torch, torch.nn.functional as F
import transformers.models.qwen3_5.modeling_qwen3_5 as M

dev = 'cuda'
MP = '/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'
T = int(os.environ.get('T', 2048)); P = int(os.environ.get('P', 512))
NFIT = int(os.environ.get('NFIT', 12)); NVAL = int(os.environ.get('NVAL', 4))
RANKS = [int(x) for x in os.environ.get('RANKS', '24,32,48').split(',')]
CL = [x for x in os.environ.get('CLOSED', 'fit:48,pca:48,fit:24,pca:24').split(',') if x]
OUT = os.environ.get('OUT', '/NAS/SJ/actquant/rloop/experiments/E-0134/results/p1/step0_fit.json')
H, K, V = 32, 128, 128

# ---- data
def load_docs(n, skip):
    import pyarrow as pa, glob
    fs = sorted(glob.glob('/SSD/huggingface/datasets/Tevatron___browsecomp-plus-corpus/default/0.0.0/*/*.arrow'))
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MP)
    rng = np.random.RandomState(134001)
    out = []
    for f in fs:
        with pa.memory_map(f) as src:
            try: tb = pa.ipc.open_stream(src).read_all()
            except Exception: tb = pa.ipc.open_file(src).read_all()
        col = 'text' if 'text' in tb.column_names else tb.column_names[-1]
        idx = rng.permutation(tb.num_rows)[:400]
        for i in idx:
            t = tb.column(col)[int(i)].as_py()
            if len(t) < 6 * T: continue
            ids = tok(t, add_special_tokens=False)['input_ids']
            if len(ids) >= T: out.append(ids[:T])
            if len(out) >= n + skip: break
        if len(out) >= n + skip: break
    return out[skip:skip + n], tok

# ---- recurrences (fp32), q/k [T,H,K] l2-normed (q scaled), v [T,H,V], g [T,H], beta [T,H]
def dense_run(q, k, v, g, beta, P0, stats=None, want_states=False):
    a = g.exp(); S = torch.zeros(H, K, V, device=dev); o = torch.empty(q.shape[0], H, V, device=dev)
    for t in range(q.shape[0]):
        S = S * a[t][:, None, None]
        kv = torch.einsum('hk,hkv->hv', k[t], S)
        S = S + k[t][:, :, None] * ((v[t] - kv) * beta[t][:, None])[:, None, :]
        o[t] = torch.einsum('hk,hkv->hv', q[t], S)
        if stats is not None and t >= 64 and t % 32 == 0:
            stats['n'] += 1; stats['Ss'] += torch.einsum('hkv,hlv->hkl', S, S)
        if t == P0 - 1: SP = S.clone()
    return o, SP, S

def red_run(U, SP, q, k, v, g, beta, P0):
    a = g.exp(); p = torch.einsum('thk,hkr->thr', k[P0:], U); z = torch.einsum('thk,hkr->thr', q[P0:], U)
    C = torch.einsum('hkr,hkv->hrv', U, SP); o = torch.empty(q.shape[0] - P0, H, V, device=dev)
    for t in range(q.shape[0] - P0):
        C = C * a[P0 + t][:, None, None]
        kv = torch.einsum('hr,hrv->hv', p[t], C)
        C = C + p[t][:, :, None] * ((v[P0 + t] - kv) * beta[P0 + t][:, None])[:, None, :]
        o[t] = torch.einsum('hr,hrv->hv', z[t], C)
    return o, C

# ---- hook state
G = dict(mode='fitstats', cur=None, acc={}, bases={}, cfg=None, met={}, orig=M.torch_chunk_gated_delta_rule)

def prep(query, key, value, g, beta):
    rep = value.shape[2] // key.shape[2]
    q = query[0].float().repeat_interleave(rep, 1); k = key[0].float().repeat_interleave(rep, 1)
    q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6) * K ** -0.5
    k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    return q, k, value[0].float(), g[0].float(), beta[0].float()

def patched(query, key, value, g, beta, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False, **kw):
    G['calls'] = G.get('calls', 0) + 1; j = G['cur']; assert use_qk_l2norm_in_kernel and query.shape[0] == 1 and initial_state is None
    q, k, v, gg, bb = prep(query, key, value, g, beta)
    mode = G['mode']
    if mode == 'fitstats':
        acc = G['acc'].setdefault(j, dict(n=0, Ss=torch.zeros(H, K, K, device=dev), Sq=torch.zeros(H, K, K, device=dev), nq=0))
        o, SP, S = dense_run(q, k, v, gg, bb, P, stats=acc)
        acc['Sq'] += torch.einsum('thk,thl->hkl', q, q); acc['nq'] += q.shape[0]
    elif mode == 'ctrl':   # own dense loop is the closed-loop control; reduced configs run open-loop from the same dense inputs
        o, SP, S = dense_run(q, k, v, gg, bb, P)
        for name, Us in G['bases'][j].items():
            orr, C = red_run(Us, SP, q, k, v, gg, bb, P)
            Sr = torch.einsum('hkr,hrv->hkv', Us, C)
            m = G['met'].setdefault(name, dict(se=[], oe=[], ne=[]))
            m['se'].append(((Sr - S).norm() / S.norm()).item())
            m['oe'].append(((orr - o[P:]).norm() / o[P:].norm()).item())
    else:                  # closed loop with reduced recurrence on tokens >= P
        Us = G['bases'][j][G['cfg']]
        od, SP, _ = dense_run(q[:P], k[:P], v[:P], gg[:P], bb[:P], P)
        orr, C = red_run(Us, SP, q, k, v, gg, bb, P)
        o = torch.cat([od, orr], 0)
    return o.to(value.dtype)[None], None

def make_bases(ranks):
    for j, a in G['acc'].items():
        Ss = a['Ss'] / a['n']; Sq = a['Sq'] / a['nq']
        Ss = Ss + 1e-6 * Ss.diagonal(dim1=1, dim2=2).mean(-1)[:, None, None] * torch.eye(K, device=dev)
        ev, evec = torch.linalg.eigh(Ss.double())
        rt = (evec * ev.clamp_min(0).sqrt()[:, None, :]) @ evec.transpose(1, 2)    # Ss^{1/2}
        Mm = rt @ Sq.double() @ rt; Mm = (Mm + Mm.transpose(1, 2)) / 2
        _, vm = torch.linalg.eigh(Mm)
        d = {}
        for r in ranks:
            d[f'pca:{r}'] = evec[:, :, -r:].flip(-1).float().contiguous()
            Q, _ = torch.linalg.qr(rt @ vm[:, :, -r:].flip(-1))
            d[f'fit:{r}'] = Q.float().contiguous()
        d['ev'] = ev  # for energy report
        G['bases'][j] = d
        G.setdefault('evs', {})[j] = ev.cpu()
    for j in G['bases']: G['bases'][j].pop('ev', None)

def main():
    t0 = time.time()
    docs, tok = load_docs(NFIT + NVAL, 0)
    assert len(docs) == NFIT + NVAL, len(docs)
    fit_docs, val_docs = docs[:NFIT], docs[NFIT:]
    print('docs', len(fit_docs), len(val_docs), time.time() - t0, flush=True)
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(MP, dtype=torch.bfloat16).to(dev).eval()
    gdn = [m for m in model.modules() if m.__class__.__name__ == 'Qwen3_5GatedDeltaNet']
    assert len(gdn) == 24, len(gdn)
    for i, m in enumerate(gdn):
        m.register_forward_pre_hook(lambda mod, a, i=i: G.__setitem__('cur', i))
    # sanity: own dense loop vs HF chunk kernel, once
    ids = torch.tensor([val_docs[0]], device=dev)
    def nll(ids):
        with torch.no_grad(): lg = model(input_ids=ids, use_cache=False).logits[0, P - 1:-1].float()
        return F.cross_entropy(lg, ids[0, P:], reduction='none')
    ref = nll(ids)
    M.torch_chunk_gated_delta_rule = patched
    # patch also reaches the module global used inside forward
    res = dict(T=T, P=P, ranks=RANKS, nfit=NFIT, nval=NVAL)
    G['mode'] = 'ctrl'; G['bases'] = {j: {} for j in range(24)}
    own = nll(ids)
    res['own_dense_vs_hf_nll_absdiff_mean'] = (own - ref).abs().mean().item(); res['hf_nll_val0'] = ref.mean().item(); res['patch_calls'] = G.get('calls', 0)
    print('own vs hf nll', res['own_dense_vs_hf_nll_absdiff_mean'], ref.mean().item(), flush=True)
    G['mode'] = 'fitstats'; G['acc'] = {}
    for i, d in enumerate(fit_docs):
        nll(torch.tensor([d], device=dev)); print('fit doc', i, time.time() - t0, flush=True)
    make_bases(RANKS)
    # energy captured by rank (state PCA spectrum)
    ev = torch.stack([G['evs'][j] for j in range(24)])    # [24,H,K] ascending
    tot = ev.sum(-1)
    res['pca_energy'] = {str(r): (ev[:, :, -r:].sum(-1) / tot).mean().item() for r in RANKS}
    G['mode'] = 'ctrl'; G['met'] = {}
    ctrl = []
    for i, d in enumerate(val_docs):
        ids = torch.tensor([d], device=dev); ctrl.append(nll(ids)); print('val ctrl', i, time.time() - t0, flush=True)
    res['open_loop'] = {n: dict(state_rel_err=float(np.mean(m['se'])), out_rel_err=float(np.mean(m['oe']))) for n, m in G['met'].items()}
    res['closed_loop'] = {'dense_own': dict(nll=torch.cat(ctrl).mean().item())}
    G['mode'] = 'red'
    for cfg in CL:
        G['cfg'] = cfg; ls = []
        for i, d in enumerate(val_docs): ls.append(nll(torch.tensor([d], device=dev)))
        dd = [(a - b).mean().item() for a, b in zip(ls, ctrl)]
        res['closed_loop'][cfg] = dict(nll=torch.cat(ls).mean().item(), dnll_per_doc=dd, dnll=float(np.mean(dd)))
        print('closed', cfg, res['closed_loop'][cfg], time.time() - t0, flush=True)
    # save bases (small) for the kernel bench / next steps
    torch.save({j: {n: u.cpu() for n, u in d.items()} for j, d in G['bases'].items()}, OUT.replace('.json', '_bases.pt'))
    res['sec'] = time.time() - t0
    json.dump(res, open(OUT, 'w'), indent=1); print(json.dumps(res, indent=1))

if __name__ == '__main__':
    main()
