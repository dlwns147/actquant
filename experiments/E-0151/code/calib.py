"""E-0151 p1 step 1-2: calibration inputs + frozen forecasts (first 2,048 positions only). HF Qwen3.5 fp32, W4 AWQ bf16-stored weights."""
import json, math, sys, time, torch, numpy as np
import torch.nn.functional as Fn
import transformers.models.qwen3_5.modeling_qwen3_5 as M
from transformers import AutoTokenizer
R = '/SSD/actquant_rloop/work/rloop/experiments/E-0151/results'
MODEL = '/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'
TR = json.load(open('/tmp/claude-0/s/743460437743/scratchpad/p1/tr.json'))[0]
tok = AutoTokenizer.from_pretrained(MODEL)
ids = tok(tok.apply_chat_template([{'role': 'user', 'content': 'Summarize the following reference text.'}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
assert len(ids) == TR['n_in'] == 18
T = 2048; seq = ids + TR['gen_ids'][:T - 18]; dev = 'cuda'
x = torch.tensor([seq], device=dev)
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
model = M.Qwen3_5ForConditionalGeneration.from_pretrained(MODEL, dtype=torch.float32).to(dev).eval()
for p in model.parameters(): p.requires_grad_(False)
NL = 8; attn_layers = [i for i, t in enumerate(model.config.text_config.layer_types) if t == 'full_attention']; assert len(attn_layers) == NL
lidx = {l: j for j, l in enumerate(attn_layers)}
BITS = (2, 3, 4)

def fqK(K, b):  # K [1,nkv,T,D]; group 128 tokens, per-channel min/max
    qm = float(2 ** b - 1); s = K.shape; g = K.reshape(s[0], s[1], s[2] // 128, 128, s[3])
    mn = g.amin(3, keepdim=True); mx = g.amax(3, keepdim=True); sc = ((mx - mn) / qm).clamp_min(1e-10)
    return (torch.clamp(torch.round((g - mn) / sc), 0, qm) * sc + mn).reshape(s)
def fqV(V, b):  # per token, 128-channel groups
    qm = float(2 ** b - 1); s = V.shape; g = V.reshape(s[0], s[1], s[2], s[3] // 128, 128)
    mn = g.amin(4, keepdim=True); mx = g.amax(4, keepdim=True); sc = ((mx - mn) / qm).clamp_min(1e-10)
    return (torch.clamp(torch.round((g - mn) / sc), 0, qm) * sc + mn).reshape(s)

class C: dK = {}; dV = {}; rec = None; eo = None
def attn_forward(self, hidden_states, position_embeddings, attention_mask=None, cache=None, **kw):
    j = lidx[self.layer_idx]
    ishape = hidden_states.shape[:-1]; hshape = (*ishape, -1, self.head_dim)
    q, gate = torch.chunk(self.q_proj(hidden_states).view(*ishape, -1, self.head_dim * 2), 2, dim=-1)
    gate = gate.reshape(*ishape, -1)
    q = self.q_norm(q.view(hshape)).transpose(1, 2)
    k = self.k_norm(self.k_proj(hidden_states).view(hshape)).transpose(1, 2)
    v = self.v_proj(hidden_states).view(hshape).transpose(1, 2)
    cos, sin = position_embeddings
    q, k = M.apply_rotary_pos_emb(q, k, cos, sin)
    if C.rec is not None: C.rec[j] = (k.detach(), v.detach(), q.detach())
    if C.eo is not None:
        o0 = Fn.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        n0 = o0.norm()
        for bk in BITS:
            kq = fqK(k, bk)
            for bv in BITS:
                oq = Fn.scaled_dot_product_attention(q, kq, fqV(v, bv), is_causal=True, enable_gqa=True)
                C.eo[(j, bk, bv)] = float((oq - o0).norm() / n0)
    if j in C.dK: k = k + C.dK[j]
    if j in C.dV: v = v + C.dV[j]
    o = Fn.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
    o = o.transpose(1, 2).reshape(*ishape, -1).contiguous() * torch.sigmoid(gate)
    return self.o_proj(o), None
M.Qwen3_5Attention.forward = attn_forward

def run():
    return model(input_ids=x, use_cache=False).logits[0]
S0 = 17  # logits[S0:T-1] predict gen tokens
with torch.no_grad():
    C.rec = {}; C.eo = {}
    lg = run()[S0:T - 1].contiguous()
    REC = C.rec; EO = C.eo; C.rec = None; C.eo = None
N = lg.shape[0]; TOPK = 128
top = lg.topk(TOPK, dim=-1).indices
def agg(lgt):
    t = lgt.gather(1, top); m = lgt.scatter(1, top, float('-inf')).logsumexp(1, keepdim=True)
    return torch.cat([t, m], 1)
Z0 = agg(lg); P0 = Z0.softmax(1)
def quad(u):  # (1/8) mean_t u^T F u
    return float(((P0 * u * u).sum(1) - (P0 * u).sum(1) ** 2).mean() / 8)
print('teacher ok N', N, 'tail mass mean', float(P0[:, -1].mean()), flush=True)
del lg

EPS = {}
for j in range(NL):
    k, v, q = REC[j]
    for b in BITS:
        EPS[(j, 'K', b)] = fqK(k, b) - k; EPS[(j, 'V', b)] = fqV(v, b) - v
def fd(eps_by_layer, t=0.01):
    outs = []
    for sgn in (1, -1):
        C.dK = {j: sgn * t * e[0] for j, e in eps_by_layer.items() if e[0] is not None}
        C.dV = {j: sgn * t * e[1] for j, e in eps_by_layer.items() if e[1] is not None}
        with torch.no_grad(): outs.append(agg(run()[S0:T - 1]))
    C.dK = {}; C.dV = {}
    return (outs[0] - outs[1]) / (2 * t)
def plan_eps(w): return {j: (EPS[(j, 'K', w[j][0])], EPS[(j, 'V', w[j][1])]) for j in range(NL)}
plans = json.load(open(f'{R}/plans.json'))
t0 = time.time()
Cj = {}
for n, w in plans.items():
    Cj[n] = quad(fd(plan_eps(w)))
print('C joint', Cj, time.time() - t0, flush=True)
chk = quad(fd(plan_eps(plans['MIX_oddK4V2']), t=0.005)); print('C MIX t=0.005', chk, flush=True)
def shadow_jsd(w):
    e = plan_eps(w); C.dK = {j: e[j][0] for j in e}; C.dV = {j: e[j][1] for j in e}
    with torch.no_grad(): q = agg(run()[S0:T - 1]).softmax(1)
    C.dK = {}; C.dV = {}; m = (P0 + q) / 2
    return float((0.5 * (P0 * (P0.clamp_min(1e-30) / m).log()).sum(1) + 0.5 * (q * (q.clamp_min(1e-30) / m).log()).sum(1)).mean())
Sh = {n: shadow_jsd(w) for n, w in plans.items()}; print('shadow JSD', Sh, flush=True)
cu = {}
for j in range(NL):
    for kind in 'KV':
        for b in BITS:
            e = {j: (EPS[(j, 'K', b)], None) if kind == 'K' else (None, EPS[(j, 'V', b)])}
            cu[(j, kind, b)] = quad(fd(e))
print('C units', time.time() - t0, flush=True)
Cd = {n: sum(cu[(j, 'K', w[j][0])] + cu[(j, 'V', w[j][1])] for j in range(NL)) for n, w in plans.items()}
G = {(j, kind, b): 0.0 for j in range(NL) for kind in 'KV' for b in BITS}
gen = torch.Generator(device=dev); gen.manual_seed(151)
for s in range(3):
    dK = {j: torch.zeros_like(REC[j][0], requires_grad=True) for j in range(NL)}
    dV = {j: torch.zeros_like(REC[j][1], requires_grad=True) for j in range(NL)}
    C.dK = dK; C.dV = dV
    lgs = run()[S0:T - 1]
    with torch.no_grad(): lab = torch.multinomial(Fn.softmax(lgs.detach(), -1), 1, generator=gen)[:, 0]
    loss = Fn.cross_entropy(lgs, lab, reduction='sum')
    loss.backward()
    for j in range(NL):
        for kind, d in (('K', dK[j]), ('V', dV[j])):
            gr = d.grad
            for b in BITS: G[(j, kind, b)] += float((EPS[(j, kind, b)] * gr).abs().sum()) / 3
    C.dK = {}; C.dV = {}; del lgs, loss, dK, dV; torch.cuda.empty_cache()
    print('G label set', s, time.time() - t0, flush=True)
Gp = {n: sum(G[(j, 'K', w[j][0])] + G[(j, 'V', w[j][1])] for j in range(NL)) / N for n, w in plans.items()}
Eo = {n: sum(EO[(j, w[j][0], w[j][1])] for j in range(NL)) for n, w in plans.items()}
dk = {}
for j in range(NL):
    k, v, q = REC[j]; nkv = k.shape[1]; qe = (q ** 2).reshape(1, nkv, -1, q.shape[2], q.shape[3]).mean((0, 2, 3))
    for b in BITS: dk[(j, b)] = float((qe * (EPS[(j, 'K', b)] ** 2).mean((0, 2))).sum())
Df = {n: sum(dk[(j, w[j][0])] for j in range(NL)) for n, w in plans.items()}
fc = dict(note='calibration = positions 0..2047 (18 prompt + 2030 doc tokens), HF fp32 W4 AWQ weights, bf16-KV teacher trajectory; forecasts apply to tokens 2049-16384 of the E-0149 document',
          units='C_joint, C_diag: nats JSD-scale (mean over positions); G: sum|eps*grad| per position (label-avg of 3 sets); e_o: sum over layers of relative attention-output L2 error; defect_key: sum_l,h,d qenergy*key MSE',
          plans=plans, C_joint=Cj, C_diag=Cd, G=Gp, e_o=Eo, defect_key=Df, C_fd_check_MIX_t0005=chk, fd_step_t=0.01, extra_shadow_jsd_full_eps=Sh,
          unit_tables=dict(C_unit={str(k): v for k, v in cu.items()}, G_unit={str(k): v / N for k, v in G.items()}, e_o={str(k): v for k, v in EO.items()}, defect={str(k): v for k, v in dk.items()}))
json.dump(fc, open(f'{R}/forecasts.json', 'w'), indent=1)
print('done', time.time() - t0)
