"""E-0121 p1 (2): per-unit KV sensitivity (unit = attention layer l (8) x KV head h (4) x K / V) for widths {2, 3, 4}, teacher-forced on the calib118
calibration data (WikiText-2 train, 32 x 2,048, seed 0: calib_ids.pt from calibids121.py), through the CACHE PATH of the vLLM fake-quant runner:
  - q, k, v of every attention layer are Hadamard-rotated (x.float() @ H_256 -> bf16, as vllm111); a unit's rotated K (per channel over each
    128-token group) or V (per token over 128-channel groups) is fake-quantized at w bits with the vllm111 fq arithmetic (fp32 min / max,
    scale = max((mx - mn) / (2^w - 1), 1e-10), rint, clamp, q * scale + mn -> bf16);
  - the KIVI g128 visibility rule of vllm111 decode: a query at position p reads keys / values j < tg(p) = ((p - 128) // 128) * 128 (p >= 256)
    from the coded copy and the rest (the recent window + the current group) in bf16; prompt length 128 (as the trace runs: nothing coded at
    prompt end) -> identical to the decode rule for every position;
  - attention in fp32 (scores, softmax, P @ V), output rotated back (@ H^T) -> bf16; GDN layers = HF fp32 chunked path (fp32 state).
Rows of one batch are configurations of ONE sequence: row 0 = no quantization (the reference; also rotated), the other rows = one unit at one
width (all other units bf16), plus 3 whole-plan rows (all 64 units at 2 / 3 / 4) and one duplicate reference row (noise floor, must be 0).
Cost c(u, w) = mean over 32 sequences x positions 127..2046 (the 1,920 predictions a trace run with prompt 128 scores) of JSD(ref || row) in
nats on the 65-bucket partition {reference top-64 tokens, rest} (the run121 trace definition); the full-vocabulary JSD is kept too.
usage: python kvcal121.py --ids calib_ids.pt --out kvcal121.pt [--n 32] [--batch 8]"""
import argparse, json, math, time
import torch
p = argparse.ArgumentParser()
p.add_argument('--ids', required=True); p.add_argument('--out', required=True); p.add_argument('--n', type=int, default=32); p.add_argument('--batch', type=int, default=8)
p.add_argument('--model', default='/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'); p.add_argument('--pl', type=int, default=128); p.add_argument('--topk', type=int, default=64); p.add_argument('--T', type=int, default=0); p.add_argument('--test', action='store_true')
a = p.parse_args()
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
from transformers import AutoModelForCausalLM
from transformers.modeling_utils import AttentionInterface
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
NL, NKV, D, G = 8, 4, 256, 128
ROW = dict(W=None)                      # [B, 8, 4, 2] int widths, 0 = bf16


def hadamard(n):
    h = torch.ones(1, 1)
    while h.shape[0] < n: h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return (h / math.sqrt(n)).to(dev)
H = hadamard(D)


def fq_k(x, w):        # x [B, Hk, T, D] bf16 rotated; per channel over 128-token groups
    B, Hk, T, _ = x.shape; xf = x.float().view(B, Hk, T // G, G, D); qm = 2.0 ** w - 1
    mn = xf.amin(3, keepdim=True); mx = xf.amax(3, keepdim=True); sc = ((mx - mn) / qm).clamp_min(1e-10)
    q = torch.round((xf - mn) / sc).clamp_(0, qm); return (q * sc + mn).to(torch.bfloat16).view(B, Hk, T, D)


def fq_v(x, w):        # per token over 128-channel groups
    B, Hk, T, _ = x.shape; xf = x.float().view(B, Hk, T, D // G, G); qm = 2.0 ** w - 1
    mn = xf.amin(-1, keepdim=True); mx = xf.amax(-1, keepdim=True); sc = ((mx - mn) / qm).clamp_min(1e-10)
    q = torch.round((xf - mn) / sc).clamp_(0, qm); return (q * sc + mn).to(torch.bfloat16).view(B, Hk, T, D)


def kvq_attn(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
    l = module.layer_idx // 4; assert module.layer_idx % 4 == 3
    B, Hq, T, _ = query.shape; Hk = key.shape[1]; rep = Hq // Hk
    qr = (query.float() @ H).to(torch.bfloat16); kr = (key.float() @ H).to(torch.bfloat16); vr = (value.float() @ H).to(torch.bfloat16)
    wb = ROW['W'][:B, l]                                                  # [B, Hk, 2]
    kq, vq = kr.clone(), vr.clone()
    for w in (2, 3, 4):
        mk = wb[..., 0] == w; mv = wb[..., 1] == w
        if bool(mk.any()): kq = torch.where(mk[:, :, None, None], fq_k(kr, w), kq)
        if bool(mv.any()): vq = torch.where(mv[:, :, None, None], fq_v(vr, w), vq)
    pos = torch.arange(T, device=dev); tg = ((pos - G).clamp_min(0) // G) * G
    coded = pos[None, :] < tg[:, None]; causal = pos[None, :] <= pos[:, None]
    out = torch.empty(B, Hq, T, D, dtype=torch.float32, device=dev)
    for hk in range(Hk):                                                  # one KV group at a time (memory)
        qh = qr[:, hk * rep:(hk + 1) * rep].float()                       # [B, rep, T, D]
        s1 = qh @ kr[:, hk:hk + 1].float().transpose(-1, -2) * scaling
        s2 = qh @ kq[:, hk:hk + 1].float().transpose(-1, -2) * scaling
        s = torch.where(coded, s2, s1).masked_fill_(~causal, float('-inf')); del s1, s2
        pr = torch.softmax(s, -1); del s
        out[:, hk * rep:(hk + 1) * rep] = (pr * coded) @ vq[:, hk:hk + 1].float() + (pr * ~coded) @ vr[:, hk:hk + 1].float()
    o = (out.to(torch.bfloat16).float() @ H.t()).to(query.dtype)
    return o.transpose(1, 2).contiguous(), None


AttentionInterface.register('kvq121', kvq_attn)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation='kvq121').to(dev).eval()
dec = model.get_decoder(); head = model.get_output_embeddings()
ids = torch.load(a.ids)['ids'][:a.n]
if a.T: ids = ids[:, :a.T]
NS, T = ids.shape
# configurations: ('ref',), ('ref2',), ('unit', u, w), ('all', w)
cfgs = [('unit', u, w) for u in range(NL * NKV * 2) for w in (2, 3, 4)] + [('all', w) for w in (2, 3, 4)] + [('ref2',)]
if a.test: cfgs = [('unit', 0, 2), ('unit', 63, 4), ('all', 2), ('ref2',)]
def wmap(c):
    W = torch.zeros(NL, NKV, 2, dtype=torch.long)
    if c[0] == 'unit': u = c[1]; W[u // 8, (u // 2) % 4, u % 2] = c[2]
    elif c[0] == 'all': W[:] = c[1]
    return W
per = a.batch - 1
batches = [cfgs[i:i + per] for i in range(0, len(cfgs), per)]
J = torch.zeros(NS, len(cfgs), dtype=torch.float64); JF = torch.zeros(NS, len(cfgs), dtype=torch.float64); DN = torch.zeros(NS, len(cfgs), dtype=torch.float64)
lo, hi = a.pl - 1, T - 1                                                  # positions 127..2046 predict tokens 128..2047
t0 = time.time()
with torch.inference_mode():
    for si in range(NS):
        x = ids[si:si + 1].to(dev)
        for bi, bc in enumerate(batches):
            rows = [('ref',)] + bc; B = len(rows)
            ROW['W'] = torch.stack([wmap(c) for c in rows]).to(dev)
            hs = dec(input_ids=x.expand(B, T).contiguous(), use_cache=False).last_hidden_state
            tgt = x[0, lo + 1:hi + 1]
            acc = torch.zeros(B, dtype=torch.float64, device=dev); accf = torch.zeros_like(acc); accn = torch.zeros_like(acc)
            for c0 in range(lo, hi, 256):
                c1 = min(c0 + 256, hi)
                lg = torch.log_softmax(head(hs[:, c0:c1]).float(), -1)     # [B, n, V]
                ref = lg[0]; v, ix = ref.topk(a.topk, -1)
                pp = torch.cat([v.exp(), (1 - v.exp().sum(-1, keepdim=True)).clamp_min(0)], -1)
                qq = lg.gather(2, ix[None].expand(B, -1, -1)).exp(); qq = torch.cat([qq, (1 - qq.sum(-1, keepdim=True)).clamp_min(0)], -1)
                m = 0.5 * (pp[None] + qq)
                kl = lambda P_, Q_: torch.where(P_ > 0, P_ * (P_.clamp_min(1e-30).log() - Q_.clamp_min(1e-30).log()), torch.zeros_like(P_)).sum(-1)
                acc += (0.5 * kl(pp[None].expand_as(qq), m) + 0.5 * kl(qq, m)).sum(-1).double()
                pr = ref.exp()[None]; mf = 0.5 * (pr + lg.exp())
                accf += (0.5 * (pr * (ref[None] - mf.clamp_min(1e-30).log())).sum(-1) + 0.5 * (lg.exp() * (lg - mf.clamp_min(1e-30).log())).sum(-1)).sum(-1).double()
                nl = -lg.gather(2, tgt[c0 - lo:c1 - lo][None, :, None].expand(B, -1, 1))[..., 0]
                accn += (nl - nl[0:1]).sum(-1).double()
                del lg, m, qq, mf, pr
            n = hi - lo
            for j, c in enumerate(bc):
                k = cfgs.index(c); J[si, k] = acc[j + 1].item() / n; JF[si, k] = accf[j + 1].item() / n; DN[si, k] = accn[j + 1].item() / n
            del hs
        el = time.time() - t0
        print(f'[kvcal121] seq {si + 1}/{NS} {el:.0f}s  ref2 {J[si, -1]:.3e}  all2 {J[si, -4]:.3e} all3 {J[si, -3]:.3e} all4 {J[si, -2]:.3e}', flush=True)
U = NL * NKV * 2
if a.test:
    print('TEST', {str(c): (float(J[0, i]), float(JF[0, i]), float(DN[0, i])) for i, c in enumerate(cfgs)}); raise SystemExit
cost = J[:, :3 * U].mean(0).view(U, 3); cost_full = JF[:, :3 * U].mean(0).view(U, 3); se = (J[:, :3 * U].std(0) / math.sqrt(NS)).view(U, 3)
out = dict(widths=[2, 3, 4], unit_order='u = (l * 4 + h) * 2 + kv (kv 0 = K, 1 = V)', cost=cost, cost_full=cost_full, cost_se=se, dnll=DN[:, :3 * U].mean(0).view(U, 3),
           whole={w: dict(jsd=float(J[:, 3 * U + i].mean()), jsd_full=float(JF[:, 3 * U + i].mean()), se=float(J[:, 3 * U + i].std() / math.sqrt(NS)), dnll=float(DN[:, 3 * U + i].mean()),
                          sum_units=float(cost[:, i].sum())) for i, w in enumerate((2, 3, 4))},
           ref2=dict(jsd_max=float(J[:, -1].abs().max()), jsd_full_max=float(JF[:, -1].abs().max())), per_seq=J, per_seq_full=JF, n_seq=NS, positions=[lo, hi], sec=time.time() - t0,
           gpu=torch.cuda.get_device_name() if dev.type == 'cuda' else 'cpu', definition=__doc__)
torch.save(out, a.out)
print(json.dumps(dict(whole=out['whole'], ref2=out['ref2'], sec=out['sec'], cost_mean={w: float(cost[:, i].mean()) for i, w in enumerate((2, 3, 4))},
                      cost_rank_K_vs_V={w: [float(cost[0::2, i].mean()), float(cost[1::2, i].mean())] for i, w in enumerate((2, 3, 4))})), flush=True)
