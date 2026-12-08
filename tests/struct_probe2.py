"""12-01 DATA-FREE STRUCTURAL SCORES (Codex R4 B1 / B2, Claude R4 review; PROJECT.md 12-01). No data pass: weights of each config only.
S1  exact SwiGLU even part. F(z) = MLP(Norm(z)) on the residual; RMSNorm is odd and SiLU(t) - SiLU(-t) = t, so
    F(z) + F(-z) = D[(G h) * (U h)] with h = Norm(z): a bilinear map. Score = sum_l ||B_x - B_fp||^2 / sum_l ||B_fp||^2 over 256 isotropic
    residual directions (two direction sets). Odd part F(z) - F(-z) scored the same way beside it.
S2  RoPE distance-variance of attention-logit error. For isotropic residual directions x, y: q = q_norm(q_proj(Norm(x))), k = k_norm(k_proj(Norm(y)))
    per head (GQA mapping), a(d) = sum_j A_j cos(d th_j) + B_j sin(d th_j), A = q1 k1 + q2 k2, B = q1 k2 - q2 k1 (HF rotate_half convention);
    score = mean over layers / heads / pairs of Var_d[a_x(d) - a_fp(d)] over 256 offsets d in [1, 16384), two seeds; also the lowest-
    frequency quarter of rotary bands only (diagnostic).
    python tests/struct_probe.py --out save/struct/Qwen3-8B.jsonl"""
import argparse, csv, json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--n', type=int, default=256); a = ap.parse_args()
from accelerate import Accelerator
from evaluator import LlamaEvaluator
from model.kv_rotation import enable_kv_rotation, self_test
from utils.func import process_dtype
m = 'Qwen3-8B'; pth = '/SSD/huggingface/Qwen'; T_ = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'
config = json.load(open('config/qwen3.json'))[m]; self_test(); enable_kv_rotation(parts='kv'); acc = Accelerator()
ev = LlamaEvaluator(config, accelerator=acc, device_map={'': 0}, model_id=f'{pth}/{m}', method={'w': ['awq_table'], 'kv': ['kivi', 'think']}, seqlen=4096, min_seqlen=8192, n_sample=128,
                    datasets=['chat:gov_report'], dtype=process_dtype('bfloat16'), bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
                    group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]}, residual_length=128, attn_sink=8,
                    k_quant_scheme='channel', v_quant_scheme='token', loss_func='jsd', last_tokens=512, awq_table=f'save/awq_table/{m}_w234_g128_pileval128x512_asym_bf16')
D_ = {'s0le': f'save/awq_table/2611231600_{m}_{T_}_s0le', 'finals': f'save/awq_table/2611101700_{m}_{T_}_finals', 'icswap': f'save/awq_table/2612011430_{m}_{T_}_icswap', 'icctl': f'save/awq_table/2612011600_{m}_{T_}_icctl'}
fpr = next(r for r in csv.DictReader(open('save/awq_table/2611050500_Qwen3-8B_axis_impact/archs.csv')) if r['axis'] == 'fp16')['arch_json']
ROWS = ['s0le:3', 's0le:6'] + [f'icswap:{i}' for i in range(8)] + ['icctl:4', 'icctl:9', 'finals:7', 'finals:13']
def arch_of(t):
    if t == 'fp16': return json.loads(fpr)
    w, i = t.split(':'); return json.loads(next(r for r in csv.DictReader(open(D_[w] + '/archs.csv')) if r['idx'] == i)['arch_json'])
def rms(ln, x):
    x = x.float(); return ln.weight.float() * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + ln.variance_epsilon)
def mlp32(L, h):
    W = L.mlp; g = h @ W.gate_proj.weight.float().T; u = h @ W.up_proj.weight.float().T; return g, u, W.down_proj.weight.float()
D = 4096; Z = {s: torch.nn.functional.normalize(torch.randn(a.n, D, generator=torch.Generator().manual_seed(7000 + s)), dim=-1).cuda() * 64.0 for s in (0, 1)}
PX = {s: (torch.nn.functional.normalize(torch.randn(a.n, D, generator=torch.Generator().manual_seed(8000 + s)), dim=-1).cuda() * 64.0,
          torch.nn.functional.normalize(torch.randn(a.n, D, generator=torch.Generator().manual_seed(9000 + s)), dim=-1).cuda() * 64.0) for s in (0, 1)}
def _pairs(s):   # Codex R4 review: distance law of uniformly sampled causal position pairs, P(d) = 2 (L - d) / (L (L - 1))
    r = np.random.default_rng(100 + s); out = []
    while len(out) < a.n:
        i, j = r.integers(0, 16384, 2)
        if i != j: out.append(abs(int(i) - int(j)))
    return torch.tensor(out).float().cuda()
OFF = {s: _pairs(s) for s in (0, 1)}
@torch.no_grad()
def measure(mod):
    Ls = mod.model.layers; cfg = mod.config; nh, nkv, hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim if hasattr(cfg, 'head_dim') else 128
    th = torch.tensor([cfg.rope_theta ** (-2 * j / hd) for j in range(hd // 2)], device='cuda').float()
    out = {'even': {}, 'odd': {}, 'rope': {}, 'rope_lo': {}}
    for s in (0, 1):
        ev_, od_, A_, B_ = [], [], [], []
        for L in Ls:
            z = Z[s]; h = rms(L.post_attention_layernorm, z); g, u, Dw = mlp32(L, h)
            ev_.append(((g * u) @ Dw.T).cpu())                                                      # even part B(h) = D[(G h) * (U h)]
            sp = torch.nn.functional.silu(g); sn = torch.nn.functional.silu(-g); od_.append(((sp + sn) * u @ Dw.T).cpu())   # odd part F(z) - F(-z) = D[(SiLU(g) + SiLU(-g)) * u]
            x, y = PX[s]; ap_ = L.self_attn
            q = ap_.q_norm((rms(L.input_layernorm, x).to(ap_.q_proj.weight.dtype) @ ap_.q_proj.weight.T).view(a.n, nh, hd)).float()
            k = ap_.k_norm((rms(L.input_layernorm, y).to(ap_.k_proj.weight.dtype) @ ap_.k_proj.weight.T).view(a.n, nkv, hd)).float()
            k = k.repeat_interleave(nh // nkv, 1); q1, q2, k1, k2 = q[..., :hd // 2], q[..., hd // 2:], k[..., :hd // 2], k[..., hd // 2:]
            A_.append(((q1 * k1 + q2 * k2) / hd ** 0.5).cpu()); B_.append(((q1 * k2 - q2 * k1) / hd ** 0.5).cpu())
        out['even'][s] = ev_; out['odd'][s] = od_; out['rope'][s] = (A_, B_)
    return out, th
def identity_check(mod, l=17):
    L = mod.model.layers[l]; z = Z[0][:32]
    def F(z_):
        h = rms(L.post_attention_layernorm, z_); g, u, Dw = mlp32(L, h); return (torch.nn.functional.silu(g) * u) @ Dw.T
    h = rms(L.post_attention_layernorm, z); g, u, Dw = mlp32(L, h); lhs = F(z) + F(-z); rhs = (g * u) @ Dw.T
    return float((lhs - rhs).norm() / rhs.norm())
def score(S, T, th):
    o = {}
    for s in (0, 1):
        for k in ('even', 'odd'):
            o[f'{k}{s}'] = float(sum(((a_ - b_) ** 2).sum() for a_, b_ in zip(S[k][s], T[k][s])) / sum((b_ ** 2).sum() for b_ in T[k][s]))
        cs = torch.cos(OFF[s][:, None] * th[None, :]).cpu(); sn = torch.sin(OFF[s][:, None] * th[None, :]).cpu(); lo = torch.arange(len(th)) >= 3 * len(th) // 4
        v_all, v_lo, v_fp = [], [], []
        for (A, B), (A0, B0) in zip(zip(*S['rope'][s]), zip(*T['rope'][s])):
            dA, dB = A - A0, B - B0                                                                  # (pairs, heads, bands)
            e = torch.einsum('phj,dj->phd', dA, cs) + torch.einsum('phj,dj->phd', dB, sn); v_all.append(e.var(-1).mean())
            el = torch.einsum('phj,dj->phd', dA[..., lo], cs[:, lo]) + torch.einsum('phj,dj->phd', dB[..., lo], sn[:, lo]); v_lo.append(el.var(-1).mean())
            a0 = torch.einsum('phj,dj->phd', A0, cs) + torch.einsum('phj,dj->phd', B0, sn); v_fp.append(a0.var(-1).mean())
        o[f'rope{s}'] = float(torch.stack(v_all).mean()); o[f'rope_lo{s}'] = float(torch.stack(v_lo).mean()); o[f'rope_rel{s}'] = float(torch.stack(v_all).mean() / torch.stack(v_fp).mean())
    return o
def rope_check(mod, l=10):
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
    L = mod.model.layers[l]; ap_ = L.self_attn; cfg = mod.config; nh, nkv, hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    x, y = PX[0][0][:4], PX[0][1][:4]; d = 3001
    q = ap_.q_norm((rms(L.input_layernorm, x).to(ap_.q_proj.weight.dtype) @ ap_.q_proj.weight.T).view(4, nh, hd)).float()
    k = ap_.k_norm((rms(L.input_layernorm, y).to(ap_.k_proj.weight.dtype) @ ap_.k_proj.weight.T).view(4, nkv, hd)).float().repeat_interleave(nh // nkv, 1)
    pos = torch.tensor([[d, 0]], device='cuda'); cos, sin = mod.model.rotary_emb(q[None, :1].transpose(1, 2).float(), pos)
    qq = q.transpose(0, 1)[None]; kk = k.transpose(0, 1)[None]                     # (1, heads, 4, hd)
    cq, sq = cos[:, 0:1].float(), sin[:, 0:1].float(); ck, sk = cos[:, 1:2].float(), sin[:, 1:2].float()
    qr, _ = apply_rotary_pos_emb(qq, qq, cq, sq); _, kr = apply_rotary_pos_emb(kk, kk, ck, sk)
    ref = (qr * kr).sum(-1) / hd ** 0.5
    th = torch.tensor([cfg.rope_theta ** (-2 * j / hd) for j in range(hd // 2)], device='cuda').float()
    q1, q2, k1, k2 = qq[..., :hd // 2], qq[..., hd // 2:], kk[..., :hd // 2], kk[..., hd // 2:]
    mine = (((q1 * k1 + q2 * k2) * torch.cos(d * th) + (q1 * k2 - q2 * k1) * torch.sin(d * th)).sum(-1)) / hd ** 0.5
    return float((mine - ref).norm() / ref.norm())
t0 = time.time(); mod = ev.sample(arch_of('fp16')); rc = rope_check(mod); print(f'[struct] rotary convention check (query at d = 3001, key at 0): {rc:.2e}', flush=True)
assert rc <= 1e-3, 'rotary convention mismatch'
idc = identity_check(mod); print(f'[struct] identity check (fp32, layer 17): {idc:.2e}', flush=True)
assert idc <= 1e-5, 'even-part identity failed'
TE, th = measure(mod); print(f'[struct] teacher measured {time.time() - t0:.0f} s', flush=True)
os.makedirs(os.path.dirname(a.out), exist_ok=True)
with open(a.out, 'w') as fo:
    for t in ['fp16'] + ROWS:
        t1 = time.time(); mod = ev.sample(arch_of(t)); S, _ = measure(mod); o = score(S, TE, th)
        fo.write(json.dumps(dict(tag=t, identity=idc, **o)) + '\n'); fo.flush()
        print(f'[struct] {t}: even {o["even0"]:.4f}/{o["even1"]:.4f} odd {o["odd0"]:.4f}/{o["odd1"]:.4f} rope {o["rope0"]:.4f}/{o["rope1"]:.4f} rope_lo {o["rope_lo0"]:.4f}/{o["rope_lo1"]:.4f} ({time.time() - t1:.0f} s)', flush=True)
print('[struct] done', flush=True)
