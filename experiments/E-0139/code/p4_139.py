"""E-0139 p4: same-2K-adjoint re-injection price R_hb (srp1) on the E-0138 p2 arm E cuts, GDN layer 21.
Arm E did not save adjoints, so they are recomputed on the same (trace, t0, c) cuts with the same estimator (calib138h: HF bf16 forward/backward,
statequant states / writeback adjoint in fp32). Speed-up only: layers before GDN #21's decoder layer run without grad (one forward per cut over ids[:c+1]);
only the last decoder layers run forward/backward. Check: per-cut loss and the layer-21 Eq. 8 cost table against the stored ones.
Replay: deployed GGA+PW codec kernel (E-0128 code74 fq125 _fq MODE 0 at prompt end, then _fdec every token, PW queue carried) on the SAME q, k, v, beta, a
as the Eq. 8 states, codec column weights = arm E's w. One continuous trajectory per trace; read at each cut: at state index t0 (after t0 tokens)
  E = S_hat - S, AE = A (S_hat_prev - S_prev), xi = S_hat - (A S_hat_prev + U);  V,U,C,R = sum (G*E)^2, (G*AE)^2, (G*AE)(G*xi), (G*xi)^2.
usage: python p4_139.py <out.npz> [ntraces] [ncuts_per_trace]"""
import sys, json, time, importlib.util
import numpy as np
import torch, torch.utils.checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer
from statequant.step_quant import fit, _normalised_inputs
from statequant.methods_ext.gga import writeback_adjoints
from statequant.patch import _LAYER, _patched
from statequant.schedule import Schedule

D138, E128 = '/SSD/actquant_rloop/E-0138', '/SSD/actquant_rloop/E-0128'
MODEL = '/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B'          # arm E's model: per-cut losses match it, not the W4 AWQ copy
spec = importlib.util.spec_from_file_location('fq74', f'{E128}/code74/fq125.py'); fq = importlib.util.module_from_spec(spec); spec.loader.exec_module(fq)
OUT = sys.argv[1]; NTR = int(sys.argv[2]) if len(sys.argv) > 2 else 24; NCUT = int(sys.argv[3]) if len(sys.argv) > 3 else 99
J, SPLIT, dev = 21, 28, 'cuda'          # GDN layer 21 sits in decoder layer 28
WID = [4, 6, 16, 32]                     # 32 = ref-vs-ref check
H, K, V = 32, 128, 128

E = torch.load(f'{D138}/p2_E_h2048.pt', map_location='cpu', weights_only=False)
assert E['names'] == list(range(24)) and E['group'] == 32
w = E['w'][J].float().to(dev).contiguous(); assert tuple(w.shape) == (H, K)
CUTS = {}
for s in E['seq_stats']: CUTS.setdefault(s['id'], []).append((s['t0'], s['c'], s['loss']))
TR = json.load(open(f'{E128}/p76/c24_traces.json'))[:NTR]; IT = {x['id']: x for x in json.load(open(f'{E128}/p76/c24_items.json'))}
tok = AutoTokenizer.from_pretrained(MODEL)

model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map=dev, attn_implementation='sdpa').eval()
for p in model.parameters(): p.requires_grad_(False)
tm = model.model; ALL = tm.layers; assert len(ALL) == 32
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
emb = model.get_input_embeddings()


class Stop(Exception): pass


def prefix_hidden(ids):
    got = {}
    def hook(mod, args, kwargs):
        got['h'] = (args[0] if args else kwargs['hidden_states']).detach(); raise Stop
    h = ALL[SPLIT].register_forward_pre_hook(hook, with_kwargs=True)
    model.eval()
    try:
        with torch.no_grad(): tm(inputs_embeds=emb(ids), use_cache=False)
    except Stop: pass
    finally: h.remove()
    return got['h']


recs, REC = {}, [True]


class Recorder:
    def __init__(self, orig, sch, bnd, pos, fam, op): self.orig, self.fam, self.op = orig, fam, op

    def __call__(self, *args, **kw):
        out = self.orig(*args, **kw)
        kw = {**dict(zip(self.op.positional, args)), **kw}
        o = out[0] if isinstance(out, tuple) else out
        if REC[0] and _LAYER.get() == 0:          # first GDN layer of the truncated model = layer 21
            o.retain_grad(); recs['r'] = (kw, o, self.fam)
        return out


def cut_forward(hid, ids, t0, c):
    """loss of window (t0, c] as calib138h; returns q, k, v, log decay, beta, adjoint input g of layer 21 over ids[:c+1]."""
    from statequant.families import Piece
    x = hid[:, :c + 1].clone().requires_grad_(True)
    tm.layers = torch.nn.ModuleList(ALL[SPLIT:]); model.train()
    try:
        with torch.enable_grad(), _patched(model, Schedule(prefill=1 << 30, decode=1, buffer_bits=0), None, carry=lambda *a: Recorder(*a)):
            recs.clear(); REC[0] = True
            h = tm(inputs_embeds=x, use_cache=False).last_hidden_state[0]
            tot = 0.
            for c0 in range(t0, c, 2048):
                c1 = min(c0 + 2048, c)
                f = lambda h_, tg: torch.nn.functional.cross_entropy(model.lm_head(h_).float(), tg, reduction='sum')
                tot = tot + torch.utils.checkpoint.checkpoint(f, h[c0:c1], ids[0, c0 + 1:c1 + 1], use_reentrant=False)
            REC[0] = False
            tot.backward()
    finally:
        tm.layers = ALL; model.eval()
    kw, o, fam = recs.pop('r')
    with torch.no_grad():
        pc = Piece(kw, fam, 0)
        q, k, lg, beta = _normalised_inputs(pc)
        v = pc.inputs()['v'].float()
        out = [z[0].detach().float() for z in (q, k, v, lg, beta, o.grad)]
    return out, float(tot)


@torch.no_grad()
def ref_states(k, v, b, a, need):
    """gga.states_at recurrence, keeping only the requested state indices (after t tokens)."""
    S = torch.zeros(H, K, V, device=dev); out = {}
    for t in range(max(need)):
        Sa = a[t][:, None, None] * S
        u = b[t][:, None] * (v[t] - torch.einsum('hkv,hk->hv', Sa, k[t]))
        S = Sa + k[t][:, :, None] * u[:, None, :]
        if t + 1 in need: out[t + 1] = S.clone()
    return out


@torch.no_grad()
def codec(width, q, k, v, lg, b, n_in, S_in, need):
    ssm = torch.zeros(2, H, V, K, device=dev); ssm[1] = S_in.transpose(-1, -2)
    Q = (torch.zeros(2, fq.M_PW, H, K, dtype=torch.uint8, device=dev), torch.zeros(2, fq.M_PW, H, device=dev),
         torch.zeros(2, fq.M_PW, H, V, dtype=torch.uint8, device=dev), torch.zeros(2, fq.M_PW, H, device=dev))
    idx = torch.tensor([1], dtype=torch.int32, device=dev); BW = torch.full((H,), width, dtype=torch.int32, device=dev)
    HL = torch.arange(H, dtype=torch.int32, device=dev)
    if width != 32:
        fq._fq[(H,)](ssm, ssm.stride(0), ssm.stride(1), idx, HL, BW, w, ssm, ssm, ssm, 0, 0, 0, 0, 0, 0, ssm, ssm, ssm, 0, 0, *Q, 1.0,
                     HC=H, H=H, REP=1, K=K, V=V, M=fq.M_PW, MODE=0, FAST=fq.S['fast'], num_warps=fq.S['nw'], enable_fp_fusion=False)
    o = torch.empty(1, H, V, dtype=torch.bfloat16, device=dev)
    out = {n_in: ssm[1].transpose(-1, -2).clone()}
    for t in range(n_in, max(need)):
        qt, kt, vt, gt, bt = q[t:t + 1], k[t:t + 1], v[t:t + 1], lg[t:t + 1], b[t:t + 1]
        fq._fdec[(H,)](ssm, ssm.stride(0), ssm.stride(1), idx, BW, w, qt, kt, vt, qt.stride(0), qt.stride(1), kt.stride(0), kt.stride(1),
                       vt.stride(0), vt.stride(1), gt, bt, o, *Q, K ** -0.5, BW, H=H, REP=1, K=K, V=V, M=fq.M_PW, FAST=fq.S['fast'], NORM=0,
                       num_warps=fq.S['nw'], enable_fp_fusion=False)
        if t + 1 in need: out[t + 1] = ssm[1].transpose(-1, -2).clone()
    return out


KEYS = ['V', 'U', 'C', 'R']
res = {k_: [] for k_ in KEYS + ['A']}; meta = []
chk = dict(loss_rel_max=0.0, ref32_rel_max=0.0, identity_rel_max=0.0, cuts_before_prompt_end=0)
T0 = time.time()
for ti, t in enumerate(TR):
    pr = tok(tok.apply_chat_template([{'role': 'user', 'content': IT[t['id']]['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True),
             add_special_tokens=False).input_ids
    assert len(pr) == t['n_in']; n_in = t['n_in']
    ids = torch.tensor(pr + t['gen_ids'], device=dev)[None]
    cuts = CUTS[t['id']][:NCUT]; cmax = max(c for _, c, _ in cuts)
    ad, tmax = {}, max(x[0] for x in cuts)
    seq = None
    for t0, c, loss0 in sorted(cuts, key=lambda x: -x[1]):
        hid = prefix_hidden(ids[:, :c + 1])          # same length as arm E's forward (bf16 results depend on it)
        (q, k, v, lg, b, g), loss = cut_forward(hid, ids, t0, c)
        chk['loss_rel_max'] = max(chk['loss_rel_max'], abs(loss - loss0) / abs(loss0))
        a = lg.exp(); assert t0 >= 8
        s = t0 - 8; gg = g[s:].clone(); gg[:8] = 0
        ad[t0] = writeback_adjoints(q[s:], k[s:], b[s:], a[s:], gg, 8)[8].cpu()
        if seq is None: seq = (q.contiguous(), k.contiguous(), v.contiguous(), lg.contiguous(), b.contiguous())     # longest cut covers every t0
        print(f'trace {ti} t0={t0} c={c} loss={loss:.5g} stored={loss0:.5g} {time.time() - T0:.0f}s', flush=True)
    q, k, v, lg, b = seq; a = lg.exp(); assert q.shape[0] >= tmax
    live = [x[0] for x in cuts if x[0] > n_in]; chk['cuts_before_prompt_end'] += len(cuts) - len(live)
    assert len(live) == len(cuts), 'cut at or before prompt end'
    need = set(live) | {x - 1 for x in live}
    S = ref_states(k, v, b, a, need | {n_in})
    hat = {bw: codec(bw, q, k, v, lg, b, n_in, S[n_in], need) for bw in WID}
    for t0, c, _ in cuts:
        G = ad[t0].to(dev); i = t0 - 1
        At = lambda X: (lambda Xa: Xa - b[i][:, None, None] * k[i][:, :, None] * torch.einsum('hk,hkv->hv', k[i], Xa)[:, None, :])(a[i][:, None, None] * X)
        Ut = b[i][:, None, None] * k[i][:, :, None] * v[i][:, None, :]
        row = {k_: [] for k_ in KEYS}
        for bw in WID:
            Eh = hat[bw][t0] - S[t0]; AE = At(hat[bw][t0 - 1] - S[t0 - 1]); xi = hat[bw][t0] - (At(hat[bw][t0 - 1]) + Ut)
            ge, ga, gx = G * Eh, G * AE, G * xi
            for k_, val in zip(KEYS, (ge * ge, ga * ga, ga * gx, gx * gx)): row[k_].append(val.sum((1, 2)).double().cpu())
            if bw == 32: chk['ref32_rel_max'] = max(chk['ref32_rel_max'], float(Eh.norm() / S[t0].norm()))
        for k_ in KEYS: res[k_].append(torch.stack(row[k_]))
        rv, ru, rc, rr = (res[k_][-1][:2] for k_ in KEYS)
        chk['identity_rel_max'] = max(chk['identity_rel_max'], float(((rv - ru - 2 * rc - rr).abs() / rv.clamp_min(1e-30)).max()))
        A = []
        for bw in (4, 6):
            err = fit(S[t0][None], torch.full((H,), bw, dtype=torch.long, device=dev), w, 32) - S[t0][None]
            A.append((G[None] * err).square().sum((0, 2, 3)).double().cpu())
        res['A'].append(torch.stack(A)); meta.append((ti, t0, c))
    del hid, S, hat, ad, seq, q, k, v, lg, b
    np.savez(OUT, **{k_: torch.stack(x).numpy() for k_, x in res.items()}, meta=np.array(meta), widths=np.array(WID), chk=np.array(json.dumps(chk)))
    print(f'trace {ti} done, {len(meta)} cuts, {time.time() - T0:.0f}s, chk {chk}, peak {torch.cuda.max_memory_allocated() / 2**30:.1f}G', flush=True)
