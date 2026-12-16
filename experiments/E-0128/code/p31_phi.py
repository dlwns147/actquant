"""E-0128 p31 step 2 (P1 swamping): per GDN head and width b in {2,4,6,8}: phi = mean_t fraction of state entries with |S_t - S_{t-1}| < Delta_b/2
(exact fp32 recurrence on E-0118 calibration sequences, bf16 model), Delta_b[k,v] = r_k*c_v (x2 at b=2: levels +-1,+-3) of the GGA dual-axis fit (uniform b,
impact factors w from calib118.pt) applied to the final state of that sequence/layer. Also gamma = mean_t exp(g_t), and mu2 = mean_t sum of (write part
where |dS|<Delta/2)^2 ... (erased write energy, unweighted) for the CAK swamping term. usage: p31_phi.py out.npz nseq"""
import sys, time, numpy as np, torch
import transformers.models.qwen3_5.modeling_qwen3_5 as M
from transformers import AutoModelForCausalLM, AutoTokenizer
import statequant.step_quant as SQ
out, NS = sys.argv[1], int(sys.argv[2]); L = 2048; WID = [2, 4, 6, 8]
cal = torch.load('calib118.pt', weights_only=False); W = [cal['w'][j].cuda() for j in range(24)]; starts = cal['starts'][:NS]
mp = '/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B'
tok = AutoTokenizer.from_pretrained(mp)
from datasets import load_dataset
ids = tok("\n\n".join(t for t in load_dataset("wikitext", "wikitext-2-raw-v1", split="train")["text"] if t.strip()), return_tensors="pt").input_ids[0]
model = AutoModelForCausalLM.from_pretrained(mp, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa").eval()
orig = M.torch_chunk_gated_delta_rule
E2 = np.zeros((24, 32, 4)); PHI = np.zeros((24, 32, 4)); MU = np.zeros((24, 32, 4)); GAM = np.zeros((24, 32)); WN = np.zeros((24, 32)); cnt = [0]

def step_of(S, w, b):  # S [1,H,K,V] -> step [H,K,V]
    x = S.float(); H = x.shape[1]; bits = torch.full((H,), b, dtype=torch.long, device=x.device); wb = w[None, :, :, None]
    qmax = (2.0 ** (b - 1) - 1) if b != 2 else 3.0
    r = SQ._half((x.abs().mean(-1, keepdim=True).clamp_min(1e-20) / wb).sqrt()); rf = r.expand_as(x).clone()
    if b == 2:
        xg = x.reshape(*x.shape[:-1], -1, 32); r2 = SQ._half((xg.abs().mean(-1).clamp_min(1e-20) / wb).sqrt()); rf = r2.repeat_interleave(32, -1)
    y0 = x / rf; c = SQ._half(y0.abs().amax(-2, keepdim=True) / qmax)
    z = torch.round(y0 / c).clamp(-qmax, qmax)
    if b == 2: y = y0 / c; z = torch.where(y >= 0, 1., -1.) * torch.where(y.abs() >= 2, 3., 1.)
    vv = rf * z; ww = wb.square(); num = (ww * vv * x).sum(-2, keepdim=True); den = (ww * vv.square()).sum(-2, keepdim=True)
    c = SQ._half(torch.where(den > 0, num / den.clamp_min(1e-30), c))
    z = torch.round(y0 / c).clamp(-qmax, qmax)
    if b == 2: y = y0 / c; z = torch.where(y >= 0, 1., -1.) * torch.where(y.abs() >= 2, 3., 1.)
    return (rf * c)[0] * (2.0 if b == 2 else 1.0), (rf * c * z - x)[0]   # step between adjacent levels (b=2: levels +-1,+-3 spaced 2); reconstruction error

def hooked(query, key, value, g, beta, **kw):
    j = cnt[0] % 24; cnt[0] += 1
    o, S_T = orig(query, key, value, g=g, beta=beta, **{**kw, 'output_final_state': True})
    with torch.no_grad():
        q, k, v, gg, bt = key.float(), key.float(), value.float(), g.float(), beta.float()
        nk, nv = k.shape[2], v.shape[2]
        if nk != nv: k = k.repeat_interleave(nv // nk, 2)
        k = torch.nn.functional.normalize(k, dim=-1, eps=1e-6)
        k, v, gg, bt = [x[0].transpose(0, 1).contiguous() for x in (k, v, gg, bt)]  # [H,T,..]
        SE = {b: step_of(S_T, W[j], b) for b in WID}; D = {b: SE[b][0] / 2 for b in WID}
        for i, b in enumerate(WID): E2[j, :, i] += SE[b][1].square().sum((1, 2)).cpu().numpy()
        S = torch.zeros_like(D[2]); acc = torch.zeros(4, 32, device='cuda', dtype=torch.float64); mu = torch.zeros(4, 32, device='cuda', dtype=torch.float64)
        for t in range(k.shape[1]):
            Sd = S * gg[:, t].exp()[:, None, None]
            kv = (Sd * k[:, t, :, None]).sum(1); dl = (v[:, t] - kv) * bt[:, t, None]
            Sn = Sd + k[:, t, :, None] * dl[:, None, :]
            if t > 0:
                d = (Sn - S).abs()
                for i, b in enumerate(WID):
                    m = d < D[b]; acc[i] += m.float().mean((1, 2)); mu[i] += ((Sn - Sd) * m).square().sum((1, 2))   # erased write part (vs decayed state)
            S = Sn
        T = k.shape[1] - 1; PHI[j] += (acc / T).T.cpu().numpy(); MU[j] += (mu / T).T.cpu().numpy(); GAM[j] += gg.exp().mean(1).cpu().numpy()
    return o, S_T
M.torch_chunk_gated_delta_rule = hooked
t0 = time.time()
for n, s in enumerate(starts):
    with torch.no_grad(): model(ids[s:s + L][None].cuda())
    print(n, time.time() - t0, flush=True)
np.savez(out, phi=PHI / NS, mu=MU / NS, gamma=GAM / NS, e2=E2 / NS, widths=WID, n=NS)
