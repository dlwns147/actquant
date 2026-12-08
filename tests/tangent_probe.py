"""12-01 MLP TANGENT PRESERVATION SCREEN (Codex R1 idea B1 + Claude R2 changes; PROJECT.md 12-01, twin/codex/R2_*).
Local, per layer: g_l(r) = MLP_l(RMSNorm_l(r)) as a function of the residual stream r entering post_attention_layernorm, evaluated on
the TEACHER residual r0 (J's 16 gov_report documents, last 512 tokens, every 4th token) for the teacher and for each config, so upstream
displacement is excluded (Codex C4). For SwiGLU f(h) = D[SiLU(Gh) * Uh] the JVP along v is
    T v = D[ SiLU(Gh) * U hv  +  Uh * SiLU'(Gh) * G hv ],  hv = J_RMSNorm(r) v      ('up term' + 'gate term')
Probes v (shared by teacher and configs):  ISO = Rademacher (E||A v||^2 = ||A||_F^2);  DATA = r0[doc perm(d), t] - r0[doc d, t]
(cross-document displacement of the same position = directions the residual stream actually moves in; Claude R2 change).
Per layer, relative errors E||x_cfg - x_fp||^2 / E||x_fp||^2 of: value f(h) (local MOE), T v (ISO, DATA), and each term separately.
    python tests/tangent_probe.py --dirs D1 D2 ... --rows D1:3,6 D2:7,13 ... --name Qwen3-8B --out save/tangent/Qwen3-8B_screen.jsonl"""
import argparse, csv, json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap = argparse.ArgumentParser(); ap.add_argument('--rows', nargs='+', required=True, help='DIR:idx,idx ...'); ap.add_argument('--name', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--sub', type=int, default=4); ap.add_argument('--doc_ids', type=int, nargs='+', default=[1, 4, 8, 21, 31, 36, 58, 62, 72, 76, 79, 93, 96, 99, 113, 123]); a = ap.parse_args()
from accelerate import Accelerator
from evaluator import LlamaEvaluator
from model.kv_rotation import enable_kv_rotation, self_test
from utils.func import process_dtype
m = a.name; pth = '/SSD/huggingface/' + ('meta-llama' if 'Llama' in m else 'Qwen'); LT, SEQ = 512, 4096
config = json.load(open({'Qwen3-8B': 'config/qwen3.json', 'Llama-3.1-8B-Instruct': 'config/llama.json'}[m]))[m]
self_test(); enable_kv_rotation(parts='kv'); acc = Accelerator()
ev = LlamaEvaluator(config, accelerator=acc, device_map={'': 0}, model_id=f'{pth}/{m}', method={'w': ['awq_table'], 'kv': ['kivi', 'think']}, seqlen=SEQ, min_seqlen=8192, n_sample=128,
                    datasets=['chat:gov_report'], dtype=process_dtype('bfloat16'), bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
                    group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]}, residual_length=128, attn_sink=8,
                    k_quant_scheme='channel', v_quant_scheme='token', loss_func='jsd', last_tokens=LT, awq_table=f'save/awq_table/{m}_w234_g128_pileval128x512_asym_bf16', doc_ids=a.doc_ids)
DOCS = []
for inp_, am_, _ in ev.train_loaders['chat:gov_report']:
    for i_ in range(inp_.shape[0]): DOCS.append(inp_[i_])
print(f'[tan] {len(DOCS)} documents of {DOCS[0].shape[0]} tokens', flush=True)
def fwd(mod, x, **kw):
    try: return mod(x, logits_to_keep=1, **kw)
    except TypeError: return mod(x, num_logits_to_keep=1, **kw)
LAYERS = None
@torch.no_grad()
def teacher_residuals(mod):
    """r0[l]: (n_doc, LT // sub, d) residual stream entering post_attention_layernorm of layer l, on the tail chunks (J's protocol)."""
    global LAYERS
    LAYERS = mod.model.layers; cap, hs = {}, []
    for l, L in enumerate(LAYERS):
        hs.append(L.post_attention_layernorm.register_forward_pre_hook(lambda m_, i_, l=l: cap.setdefault(l, []).append(i_[0][0].detach()) if CAP[0] else None))
    R = {l: [] for l in range(len(LAYERS))}
    for d in DOCS:
        x = d.view(1, -1).cuda(); pre, tail = x[:, :-LT], x[:, -LT:]
        o = fwd(mod, pre, use_cache=True); pkv = o.past_key_values; CAP[0] = True; cap.clear()
        for c in range(0, LT, 128): o = fwd(mod, tail[:, c:c + 128], past_key_values=pkv, use_cache=True); pkv = o.past_key_values
        CAP[0] = False
        for l in cap: R[l].append(torch.cat(cap[l], 0)[::a.sub].to(torch.bfloat16))
        del o, pkv
    for h in hs: h.remove()
    return {l: torch.stack(R[l]) for l in R}
CAP = [False]
def rms_jvp(ln, r, v):
    """RMSNorm y = w * r / s, s = sqrt(mean(r^2) + eps): returns y and J v = w * (v / s - r * mean(r v) / s^3)."""
    rf, vf = r.float(), v.float(); s = torch.sqrt(rf.pow(2).mean(-1, keepdim=True) + ln.variance_epsilon); w = ln.weight.float()
    return (w * rf / s), w * (vf / s - rf * (rf * vf).mean(-1, keepdim=True) / s ** 3)
NSEED = 2
@torch.no_grad()
def block_terms(l, r, P):
    """Composite F(z) = MLP(Norm(z)) on residual z (Codex R2: common coordinates under AWQ ln-scale folding). P = {probe name: v}."""
    L = LAYERS[l]; mlp = L.mlp; dt = mlp.gate_proj.weight.dtype; ln = L.post_attention_layernorm
    h, _ = rms_jvp(ln, r, r); h = h.to(dt)
    g, u = mlp.gate_proj(h).float(), mlp.up_proj(h).float(); sg = torch.sigmoid(g); s = g * sg; ds = sg * (1 + g * (1 - sg))
    out = {'val': mlp.down_proj((s * u).to(dt)).float()}
    for sd in range(NSEED):
        perm = torch.roll(torch.arange(r.shape[0]), sd + 1); out[f'fd{sd}'] = out['val'][perm] - out['val']   # finite version of DATA probe sd
    for nm, v in P.items():
        _, hv = rms_jvp(ln, r, v); hv = hv.to(dt)
        up_t = mlp.down_proj((s * mlp.up_proj(hv).float()).to(dt)).float(); ga_t = mlp.down_proj((u * ds * mlp.gate_proj(hv).float()).to(dt)).float()
        out[nm] = up_t + ga_t
        if nm.endswith('0'): out[nm + '_up'] = up_t; out[nm + '_gate'] = ga_t
    return out
def probes(l, r):
    """r = TEACHER residual (n_doc, n_tok, d); probes shared by teacher, local and full-path scores. iso<s>: Rademacher x residual RMS (seed s);
    dat<s>: r0[doc roll(s+1)] - r0 at the same position (E[v v^T] = 2 Cov over documents)."""
    P = {}
    for sd in range(NSEED):
        gen = torch.Generator(device='cuda').manual_seed(1000 + l + 100000 * sd)
        P[f'iso{sd}'] = (torch.randint(0, 2, r.shape, generator=gen, device='cuda') * 2 - 1).to(r.dtype) * r.float().pow(2).mean().sqrt().to(r.dtype)
        P[f'dat{sd}'] = r[torch.roll(torch.arange(r.shape[0]), sd + 1)] - r
    return P
def selftest(l, n=64):
    """Codex R2 controls before scoring: analytic composite JVP vs autodiff (fp32) and invariance under a function-preserving
    AWQ-type rescaling (Norm weight * c, gate/up columns / c). Both must be <= 1e-5 relative."""
    L = LAYERS[l]; mlp = L.mlp; ln = L.post_attention_layernorm
    W = {k: getattr(mlp, k).weight.detach().float() for k in ('gate_proj', 'up_proj', 'down_proj')}; w = ln.weight.detach().float(); eps = ln.variance_epsilon
    z = torch.randn(n, w.numel(), device='cuda'); v = torch.randn_like(z)
    def F(z, w, G, U):
        h = w * z / torch.sqrt(z.pow(2).mean(-1, keepdim=True) + eps); g = h @ G.T; return (torch.nn.functional.silu(g) * (h @ U.T)) @ W['down_proj'].T
    def A(z, v, w, G, U):
        s_ = torch.sqrt(z.pow(2).mean(-1, keepdim=True) + eps); h = w * z / s_; hv = w * (v / s_ - z * (z * v).mean(-1, keepdim=True) / s_ ** 3)
        g, u = h @ G.T, h @ U.T; sg = torch.sigmoid(g); return ((g * sg) * (hv @ U.T) + u * sg * (1 + g * (1 - sg)) * (hv @ G.T)) @ W['down_proj'].T
    _, jv = torch.func.jvp(lambda z_: F(z_, w, W['gate_proj'], W['up_proj']), (z,), (v,)); an = A(z, v, w, W['gate_proj'], W['up_proj'])
    e1 = float((an - jv).norm() / jv.norm())
    c = torch.exp(0.5 * torch.randn_like(w)); an2 = A(z, v, w * c, W['gate_proj'] / c, W['up_proj'] / c); f1, f2 = F(z, w, W['gate_proj'], W['up_proj']), F(z, w * c, W['gate_proj'] / c, W['up_proj'] / c)
    e2, e3 = float((an2 - an).norm() / an.norm()), float((f2 - f1).norm() / f1.norm())
    print(f'[tan] selftest layer {l}: analytic vs autodiff JVP {e1:.2e}, rescale-invariance JVP {e2:.2e} / value {e3:.2e}', flush=True)
    assert e1 <= 1e-5 and e2 <= 1e-5 and e3 <= 1e-5, 'Codex R2 control failed: stop before scoring'
    return e1, e2, e3
fp = next(r for r in csv.DictReader(open('save/awq_table/2611050500_Qwen3-8B_axis_impact/archs.csv')) if r['axis'] == 'fp16')['arch_json']
t0 = time.time(); mod = ev.sample(json.loads(fp)); R0 = teacher_residuals(mod)
ST = [selftest(l) for l in (0, len(LAYERS) // 2, len(LAYERS) - 1)]
TE = {}
for l in R0:
    r = R0[l].cuda(); TE[l] = {k: v.to(torch.bfloat16).cpu() for k, v in block_terms(l, r, probes(l, r)).items()}
print(f'[tan] teacher: {len(R0)} layers, residual {tuple(R0[0].shape)}, keys {list(TE[0])}, {time.time() - t0:.0f} s', flush=True)
KEYS = list(TE[0])
os.makedirs(os.path.dirname(a.out), exist_ok=True); done = {(json.loads(x)['dir'], json.loads(x)['idx']) for x in open(a.out)} if os.path.exists(a.out) else set()
todo = [('fp16', {'idx': 'fp16', 'arch_json': fp})] if ('fp16', 'fp16') not in done else []   # Codex R2 control 3: FP16 vs itself = 0
for spec in a.rows:
    d, ids = spec.rsplit(':', 1); ids = set(ids.split(','))
    todo += [(d, r) for r in csv.DictReader(open(d + '/archs.csv')) if r['idx'] in ids and (d, r['idx']) not in done]
def rel_doc(S, T):
    """per-document relative error sum_tok ||S - T||^2 / sum_tok ||T||^2 -> (n_doc,)"""
    return ((S - T).pow(2).sum((-1, -2)) / T.pow(2).sum((-1, -2)).clamp_min(1e-12))
with open(a.out, 'a') as fo:
    for d, row in todo:
        t1 = time.time(); mod = ev.sample(json.loads(row['arch_json'])); RX = teacher_residuals(mod)
        doc = {k: [] for k in KEYS}; docF = {k: [] for k in KEYS}
        for l in R0:
            r = R0[l].cuda(); P = probes(l, r); S = block_terms(l, r, P); SF = block_terms(l, RX[l].cuda(), P)
            for k in KEYS:
                T = TE[l][k].cuda().float(); doc[k].append(rel_doc(S[k], T).cpu()); docF[k].append(rel_doc(SF[k], T).cpu())
        per = {k: torch.stack(v).mean(1).tolist() for k, v in doc.items()}; perF = {k: torch.stack(v).mean(1).tolist() for k, v in docF.items()}   # per layer (mean over docs)
        pdoc = {k: torch.stack(v).mean(0).tolist() for k, v in doc.items()}; pdocF = {k: torch.stack(v).mean(0).tolist() for k, v in docF.items()}  # per doc (mean over layers)
        rec = dict(dir=d, idx=row['idx'], budget=row.get('budget'), part=row.get('part'), per_layer=per, per_layer_full=perF, per_doc=pdoc, per_doc_full=pdocF,
                   **{k.upper(): float(np.mean(v)) for k, v in per.items()}, **{'F_' + k.upper(): float(np.mean(v)) for k, v in perF.items()}, selftest=ST, sec=round(time.time() - t1, 1))
        fo.write(json.dumps(rec) + '\n'); fo.flush()
        print(f'[tan] {d.split("_")[-1]} {row["idx"]}: VAL {rec["VAL"]:.4f} ISO0/1 {rec["ISO0"]:.4f}/{rec["ISO1"]:.4f} DAT0/1 {rec["DAT0"]:.4f}/{rec["DAT1"]:.4f} FD0 {rec["FD0"]:.4f} | full: VAL {rec["F_VAL"]:.4f} DAT0 {rec["F_DAT0"]:.4f} ISO0 {rec["F_ISO0"]:.4f} | {rec["sec"]} s', flush=True)
print('[tan] done', flush=True)
