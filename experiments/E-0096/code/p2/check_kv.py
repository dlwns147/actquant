"""p2 smoke check: with the rotation off the engine's stored K/V codes equal a fake KIVI-4 (e61.fq_asym min-max RTN, groups of 32 tokens per channel for K, 32 channels per token for V)
of the raw (unrotated) keys / values. 2 prompts (first 2 items), prefill + join (path 1) and 96 decode steps (path 2, ring -> pack). Layers: first and last attention layer.
Codes compared as integers (stored int32 words unpacked by shift/mask vs fake codes round((x-mn)/scale) in fp32 from the raw BF16 tensors); dequantised values compared to fq_asym."""
import json, sys, os, torch
import norot  # Hadamard off
import arms68 as R, mathscore as M, hyb93b as H, engine93hq as Q, hyb93hp as HP
from e61 import fq_asym
from sampler import SEED_BASE, reference_warpers, inverse_cdf
sys.stdout.reconfigure(line_buffering=True)
its = json.load(open('/SSD/actquant_rloop/work/rloop/experiments/E-0090/results/items/items.json'))[:2]
model, tok = R.load_model(os.environ['M4B']); R.set_weights(model, 'bf16')
for q in model.parameters(): q.requires_grad_(False)
eng = Q.EnginePKQ(model, kvb={i: 4 for i in H.Engine(model).att}, pace_on=False, graph=False)
att = eng.att; LS = [att[0], att[-1]]; raw = {}   # (item key, layer) -> [K, V] lists of (nkv, n, D)
oj = Q.PKSliceQ.join
def join(s, r, c1, L):
    for i in LS: raw[(r, i)] = [c1.layers[i].keys[0].clone(), c1.layers[i].values[0].clone()]
    return oj(s, r, c1, L)
Q.PKSliceQ.join = join
ou = HP.PKLayer.update
def upd(s, k, v, *a, **kw):
    for i in LS:
        if s is cur[0].cache.layers[i]:
            for r in range(k.shape[0]):
                if cur[0].items[r] is not None:
                    raw[(r, i)][0] = torch.cat([raw[(r, i)][0], k[r, :, :1].clone()], 1); raw[(r, i)][1] = torch.cat([raw[(r, i)][1], v[r, :, :1].clone()], 1)
    return ou(s, k, v, *a, **kw)
HP.PKLayer.update = upd; Q.PKLayerQ.update = upd
cur = [None]; os_ = eng.step
def step(sl, toks): cur[0] = sl; return os_(sl, toks)
eng.step = step
gens = {}
def choose(lg, it, n): return int(torch.argmax(lg))
items = [dict(ids=tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids, cap=96, key=x['idx'], x=x, stops=()) for x in its]
with torch.no_grad(): eng.run(items, 2, 4096, choose)
sl = eng._slices[0]; res = []
P = HP.p80()
for r in range(2):
    n = int(sl.done[r]) if r in sl.done else None
    for i in LS:
        Ly = sl.cache.layers[i]; K, V = raw[(r, i)]; t = Ly.lens[r].item() if Ly.lens is not None else None
        t = items[r]['ids'].__len__() + 96 - 1  # tokens in cache after the run
        tp = eng._target(t); assert K.shape[1] >= tp, (K.shape, tp)
        Kq, Vq = Ly.deq_row(r, tp)           # (nkv, tp, D) dequantised from stored codes
        Kf = fq_asym(K[:, :tp], 4, 32, dim=-2); Vf = fq_asym(V[:, :tp], 4, 32, dim=-1)
        # integer codes: stored words -> codes; fake codes recomputed in fp32
        rows = slice(r * Ly.nkv, (r + 1) * Ly.nkv)
        def codes(w, mx, mn, b=4): return ((w.unsqueeze(-1) >> P['_sh'](b, w.device)) & 15)
        kcs = codes(Ly.kc[rows][:, :, :tp * 4 // 32], None, None).reshape(Ly.nkv, K.shape[2], tp).transpose(1, 2)
        vcs = codes(Ly.vc[rows][:, :tp], None, None).reshape(Ly.nkv, tp, V.shape[2])
        def fcodes(x, dim):
            xt = x.float().movedim(dim, -1); sh = xt.shape; g = xt.reshape(*sh[:-1], sh[-1] // 32, 32)
            mn, mx = g.amin(-1, keepdim=True), g.amax(-1, keepdim=True); s = ((mx - mn) / 15).clamp_min(1e-10)
            return torch.round((g - mn) / s).clamp(0, 15).to(torch.int32).reshape(sh).movedim(-1, dim)
        kcf = fcodes(K[:, :tp], -2); vcf = fcodes(V[:, :tp], -1)
        d = dict(row=r, layer=i, tokens_checked=tp, prompt_len=len(items[r]['ids']),
                 K_code_mismatch=int((kcs != kcf).sum()), K_codes=kcf.numel(), V_code_mismatch=int((vcs != vcf).sum()), V_codes=vcf.numel(),
                 K_deq_maxabs=float((Kq.float() - Kf.float()).abs().max()), V_deq_maxabs=float((Vq.float() - Vf.float()).abs().max()),
                 K_deq_bitwise_equal_frac=float((Kq == Kf).float().mean()), V_deq_bitwise_equal_frac=float((Vq == Vf).float().mean()),
                 K_range=float(K[:, :tp].float().abs().max()))
        res.append(d); print(json.dumps(d))
json.dump(res, open('/SSD/actquant_rloop/work/rloop/experiments/E-0096/results/p2/check_kv.json', 'w'), indent=1)
# identity check: rot == identity, hadamard patched
x = torch.randn(3, 5, 256, device='cuda', dtype=torch.bfloat16); print('rot(x)==x bitwise:', bool((HP.rot(x) == x).all()), 'D', 256)
