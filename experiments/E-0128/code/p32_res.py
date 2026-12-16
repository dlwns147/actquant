"""E-0128 p32 step 0: per-step residual statistics of the DEPLOYED codec (GGA re-rounded every token + PureWrite-S8 queue (m = 8, fp8 e4m3 per-vector scales);
b = 16: fp16 of the full update every step) on the E-0118 calibration sequences (same starts as p31), bf16 model, exact fp32 reference recurrence feeding the codec's own logical state.
Per layer / head / width b: residual r_t = S_codec_t - (A S_codec_(t-1) + beta k v^T) [H,K,V]  (A x = a (x - beta k (k^T x)), a = exp(g_t)).
Saves, with G2 = per-entry mean squared adjoint (p32_g2.py): wsum_lag[l,H] = mean_t sum_e G2_e r_t,e r_(t-l),e  (l = 0..LAG), mu2w[H] = sum_e G2_e mu_e^2 (mu_e = time mean of r_e),
er2[H] = mean_t sum r^2 (unweighted), gamma[H] = mean_t a_t, T. usage: p32_res.py out.npz nseq widths(comma) g2.pt"""
import sys, time, numpy as np, torch
import transformers.models.qwen3_5.modeling_qwen3_5 as M
from transformers import AutoModelForCausalLM, AutoTokenizer
from statequant.step_quant import fit
out, NS, WID, G2F = sys.argv[1], int(sys.argv[2]), [int(x) for x in sys.argv[3].split(',')], sys.argv[4]
L = 2048; LAG = 16; MPW = 8
cal = torch.load('calib118.pt', weights_only=False); W = [cal['w'][j].cuda().float() for j in range(24)]; starts = cal['starts'][:NS]
G2d = torch.load(G2F, weights_only=False)['G2']; names = sorted(G2d); G2 = [G2d[n].cuda().float() for n in names]
mp = '/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B'
tok = AutoTokenizer.from_pretrained(mp)
from datasets import load_dataset
ids = tok("\n\n".join(t for t in load_dataset("wikitext", "wikitext-2-raw-v1", split="train")["text"] if t.strip()), return_tensors="pt").input_ids[0]
model = AutoModelForCausalLM.from_pretrained(mp, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa").eval()
orig = M.torch_chunk_gated_delta_rule
BAD = np.zeros((len(WID), 24, 32)); nw = len(WID); WL = np.zeros((nw, 24, LAG + 1, 32)); MU2 = np.zeros((nw, 24, 32)); ER2 = np.zeros((nw, 24, 32)); GAM = np.zeros((24, 32)); cnt = [0]; TT = [0]

def fp8v(x):
    s = x.abs().amax(-1, keepdim=True) / 448.0; sf = torch.where(s > 0, s, torch.ones_like(s))
    return (x / sf).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * sf

def run_width(b, kk, v, a, bt, w, g2):
    H, T, K = kk.shape; V = v.shape[-1]
    O = torch.zeros(H, K, V, device='cuda'); S = torch.zeros_like(O); P = torch.zeros(H, MPW, K, device='cuda'); Vq = torch.zeros(H, MPW, V, device='cuda')
    bits = torch.full((H,), b, dtype=torch.long, device='cuda')
    rbuf = torch.zeros(LAG + 1, H, K, V, device='cuda'); sumr = torch.zeros_like(O); wl = torch.zeros(LAG + 1, H, device='cuda', dtype=torch.float64); er2 = torch.zeros(H, device='cuda', dtype=torch.float64); n = 0
    for t in range(T):
        k_, v_, a_, b_ = kk[:, t], v[:, t], a[:, t, None, None], bt[:, t, None, None]
        kS = torch.einsum('hk,hkv->hv', k_, S); Sfull = a_ * (S - b_ * k_[:, :, None] * kS[:, None, :]) + b_ * k_[:, :, None] * v_[:, None, :]
        if b == 16: Sn = Sfull.half().float()
        else:
            kO = torch.einsum('hk,hkv->hv', k_, O); AO = a_ * (O - b_ * k_[:, :, None] * kO[:, None, :])
            kP = (P * k_[:, None, :]).sum(-1); AP = a[:, t, None, None] * (P - bt[:, t, None, None] * kP[..., None] * k_[:, None, :])
            R = fp8v(AP); Oin = AO + R[:, 0, :, None] * Vq[:, 0, None, :]
            O = fit(Oin[None], bits, w, 32)[0]
            P = torch.cat([R[:, 1:], fp8v(bt[:, t, None] * k_)[:, None]], 1); Vq = torch.cat([Vq[:, 1:], fp8v(v_)[:, None]], 1)
            Sn = O + torch.einsum('hjk,hjv->hkv', P, Vq)
        r = Sn - Sfull; S = Sn
        rbuf = torch.roll(rbuf, 1, 0); rbuf[0] = r
        if t >= LAG:
            wl += torch.einsum('hkv,lhkv->lh', g2 * r, rbuf).double(); sumr += r; er2 += r.square().sum((1, 2)).double(); n += 1
    mu = sumr / n
    return (wl / n).cpu().numpy(), (g2 * mu.square()).sum((1, 2)).double().cpu().numpy(), (er2 / n).cpu().numpy(), n

def hooked(query, key, value, g, beta, **kw):
    j = cnt[0] % 24; cnt[0] += 1
    o, S_T = orig(query, key, value, g=g, beta=beta, **{**kw, 'output_final_state': True})
    with torch.no_grad():
        k, v, gg, bt = key.float(), value.float(), g.float(), beta.float()
        nk, nv = k.shape[2], v.shape[2]
        if nk != nv: k = k.repeat_interleave(nv // nk, 2)
        k = torch.nn.functional.normalize(k, dim=-1, eps=1e-6)
        k, v, gg, bt = [x[0].transpose(0, 1).contiguous() for x in (k, v, gg, bt)]
        a = gg.exp(); GAM[j] += a.mean(1).cpu().numpy()
        for i, b in enumerate(WID):
            wl, mu2, er2, n = run_width(b, k, v, a, bt, W[j], G2[j]); BAD[i, j] += (~np.isfinite(wl).all(0)) | (~np.isfinite(mu2)); WL[i, j] += np.nan_to_num(wl, nan=0.0, posinf=0.0, neginf=0.0); MU2[i, j] += mu2; ER2[i, j] += er2; TT[0] = n
    return o, S_T
M.torch_chunk_gated_delta_rule = hooked
t0 = time.time()
for n, s in enumerate(starts):
    with torch.no_grad(): model(ids[s:s + L][None].cuda())
    print(n, time.time() - t0, flush=True)
np.savez(out, wlag=WL / NS, mu2w=MU2 / NS, er2=ER2 / NS, gamma=GAM / NS, bad=BAD, widths=WID, n=NS, T=TT[0], lag=LAG, names=names)
