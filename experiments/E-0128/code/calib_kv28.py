"""E-0128 p28: KV unit costs by the SAME Eq. 8 protocol as the state (E-0118 calib118.py): same model (M4B, bf16 W16), same data (32 WikiText-2 train
sequences x 2048 tokens, torch.Generator seed 0 starts, identical code path), same loss (summed next-token CE), same estimator
    C_{u,b} = 1 / (2 N) sum_{n<N} || G_{u,n} (.) (Q_b(X_{u,n}) - X_{u,n}) ||_F^2        (squared elementwise adjoint x quantization error)
Only the perturbed tensor differs: X = the K or V cache of one attention layer (what the paged cache holds: Hadamard-256 rotated, bf16), Q_b = KIVI g128 fake quant
(K per channel over 128-token groups, V per token over 128-channel groups, asym min/max, qmax 2^b - 1, rint; = vllm121._fq_group_kv arithmetic), G = dL / dX by autograd.
One 'snapshot' n = the full cache of one trace (2048 tokens, all heads); N = 32 traces (state: N = 64 reservoir snapshots of one state each).
Writes npz: cost [8 layers, 2 (K,V), 3 widths (4,3,2)], per-trace cost [N, 8, 2, 3], per-kv-head cost [N, 8, 2, 3, nkv], first-order term <G, err> per trace.
usage: python calib_kv28.py --model $M4B --out kv28.npz [--seed 0] [--n 32] [--L 2048]"""
import argparse, json, time
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer, AttentionInterface
from transformers.integrations.sdpa_attention import sdpa_attention_forward

p = argparse.ArgumentParser()
p.add_argument("--model", required=True); p.add_argument("--n", type=int, default=32); p.add_argument("--L", type=int, default=2048)
p.add_argument("--out", required=True); p.add_argument("--seed", type=int, default=0)
a = p.parse_args()
from datasets import load_dataset
tok = AutoTokenizer.from_pretrained(a.model)
text = "\n\n".join(t for t in load_dataset("wikitext", "wikitext-2-raw-v1", split="train")["text"] if t.strip())
ids = tok(text, return_tensors="pt").input_ids[0]
g = torch.Generator().manual_seed(a.seed)
starts = torch.randint(0, len(ids) - a.L, (a.n,), generator=g)
calib = torch.stack([ids[s:s + a.L] for s in starts.tolist()])
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa").eval()
dev = next(model.parameters()).device
WIDTHS = [4, 3, 2]; G = 128


def hadamard(n):
    H = torch.ones(1, 1)
    while H.shape[0] < n: H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    return H / n ** 0.5


REC = {}; HM = {}


def attn(module, query, key, value, attention_mask, **kw):
    D = key.shape[-1]
    if D not in HM: HM[D] = hadamard(D).to(key.device)
    H = HM[D]
    rot = lambda x: (x.float() @ H).to(torch.bfloat16)
    qr, kr, vr = rot(query), rot(key), rot(value)
    kr.retain_grad(); vr.retain_grad()
    REC[module.layer_idx] = (kr, vr)
    o, w = sdpa_attention_forward(module, qr, kr, vr, attention_mask, **kw)
    return (o.float() @ H.T).to(torch.bfloat16), w


AttentionInterface.register("gga28", attn)
model.set_attn_implementation("gga28")


def fqK(x, b):
    """x [T, nkv, D] fp32 -> KIVI K: per channel over each 128-token group"""
    T, h, D = x.shape; xg = x.reshape(T // G, G, h, D); mn = xg.amin(1, keepdim=True); mx = xg.amax(1, keepdim=True); q = float(2 ** b - 1)
    sc = ((mx - mn) / q).clamp_min(1e-10); y = torch.round((xg - mn) / sc).clamp(0, q)
    return (y * sc + mn).reshape(T, h, D)


def fqV(x, b):
    """x [T, nkv, D] fp32 -> KIVI V: per token over each 128-channel group"""
    T, h, D = x.shape; xg = x.reshape(T, h, D // G, G); mn = xg.amin(-1, keepdim=True); mx = xg.amax(-1, keepdim=True); q = float(2 ** b - 1)
    sc = ((mx - mn) / q).clamp_min(1e-10); y = torch.round((xg - mn) / sc).clamp(0, q)
    return (y * sc + mn).reshape(T, h, D)


for pp in model.parameters(): pp.requires_grad_(False)
emb = model.get_input_embeddings()
per = []; perh = []; fo = []; t0 = time.time(); layers = None
for i in range(a.n):
    REC.clear()
    x = emb(calib[i:i + 1].to(dev)).detach().requires_grad_(True)
    with torch.enable_grad():
        logits = model(inputs_embeds=x, use_cache=False).logits
        loss = torch.nn.functional.cross_entropy(logits[0, :-1].float(), calib[i, 1:].to(dev), reduction="sum")
        loss.backward()
    layers = sorted(REC); assert len(layers) == 8, layers
    c = np.zeros((8, 2, 3)); ch = None; f1 = np.zeros((8, 2, 3))
    with torch.no_grad():
        for li, l in enumerate(layers):
            for u, (t, fq) in enumerate(zip(REC[l], (fqK, fqV))):
                X = t[0].transpose(0, 1).float(); Gd = t.grad[0].transpose(0, 1).float()       # [T, nkv, D]
                assert X.shape[0] == a.L and torch.isfinite(Gd).all()
                if ch is None: ch = np.zeros((8, 2, 3, X.shape[1]))
                for j, b in enumerate(WIDTHS):
                    err = fq(X, b) - X
                    sq_ = (Gd * err).square().sum((0, 2)).double().cpu().numpy()                # per kv head
                    ch[li, u, j] = sq_ / 2; c[li, u, j] = sq_.sum() / 2; f1[li, u, j] = (Gd * err).sum().item()
    per.append(c); perh.append(ch); fo.append(f1)
    del logits, loss, x; REC.clear()
per = np.array(per); perh = np.array(perh); fo = np.array(fo)
cost = per.mean(0); se = per.std(0, ddof=1) / np.sqrt(len(per))
h1 = per[:len(per) // 2].mean(0); h2 = per[len(per) // 2:].mean(0)
np.savez(a.out, cost=cost, per_trace=per, per_head=perh, first_order=fo, se=se, half1=h1, half2=h2, widths=np.array(WIDTHS), layers=np.array(layers), starts=starts.numpy(), seed=a.seed)
print(json.dumps(dict(wall_s=time.time() - t0, layers=layers, cost_mean_over_units={b: float(cost[..., j].mean()) for j, b in enumerate(WIDTHS)},
                      rel_se_median=float(np.median(se / np.maximum(cost, 1e-30))))))
