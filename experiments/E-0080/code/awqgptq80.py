# E-0080: E-0068's awqgptq61.py that also stores the W4 integer codes / scales / zeros (packed) instead of BF16 values
"""E-0061 step 1: AWQ scaling + GPTQ (group 128, asymmetric) on the decoder nn.Linear layers of Qwen3.5-2B: attention
q/k/v/o, MLP, GDN in_proj_qkv / in_proj_z / out_proj. Prereg r2 (standard released GDN recipe): GDN in_proj_a and
in_proj_b (decay / beta gates) stay BF16 (KEEP_BF16): they get no Hessian, no AWQ scale and no GPTQ, so the sequential
GPTQ of later layers sees BF16 gates. (r1 quantized them too; its outputs are in results/discarded_r1/.)

Why an adapter: search_tf5's AWQ (quant/awq_utils/auto_scale.py) dispatches on the decoder-layer class (Llama / Qwen2 /
...) and has no Qwen3.5 branch (GDN layers, gated attention); its GPTQ (quant/gptq.py GPTQ.run) assumes
model.model.layers and one causal mask for every layer. The algorithmic pieces are reused unchanged and read-only:
  - AWQ scale search = auto_scale.py `_search_module_scale_per_linear` (n_grid 20, s = mean|x|^ratio normalised by
    sqrt(max*min), RTN fake quant of W*s then /s, loss = MSE of the inspected module's output), re-implemented here
    with the same formula because the original function is a closure inside auto_scale_block;
  - pseudo quant = quant/awq_utils/quantizer.pseudo_quantize_tensor (the search-time quantizer);
  - GPTQ = quant/gptq.py GPTQ_METHOD.fasterquant + Quantizer (asym, per-channel groups of 128, percdamp 0.01,
    act_order False = the project default, static_groups False).
Scale groups (only those that fold exactly into a preceding op, as AWQ does):
  input_layernorm   -> linear_attn.{in_proj_qkv,in_proj_z}  (GDN layers; inspect linear_attn; in_proj_a / b are BF16
                       consumers of the same norm: a real fold multiplies their columns by 1/s in BF16, not simulated)
  input_layernorm   -> self_attn.{q_proj,k_proj,v_proj}                          (attention layers; inspect self_attn)
  post_attention_ln -> mlp.{gate_proj,up_proj}                                   (inspect mlp)
  mlp.up_proj       -> mlp.down_proj                                             (inspect down_proj)
No scale for linear_attn.out_proj (its input is the gated per-head RMSNorm output: the norm weight is shared across
heads, so a per-channel scale cannot fold) nor self_attn.o_proj (input = attention output x sigmoid(gate): no linear
producer); these get GPTQ only (AWQ likewise skips o_proj when v_proj / o_proj shapes differ). AWQ clipping is not
applied (GPTQ chooses the grid). Folding is simulated exactly: W_eff = GPTQ(W diag(s)) diag(s)^-1 on the consumer
(row-scaling the producer, i.e. the norm or up_proj rows, is exact for a per-row group quantizer), so the norm / up_proj
weights stay unchanged here.
Sequential (standard GPTQ): layer i is calibrated on the outputs of the already-quantized layers < i.
Output: <outdir>/w<b>.safetensors (dequantized BF16 weights of every quantized linear, keyed by module name) and
<results>/qweights/w<b>_meta.json (calibration set, tokens, time, per-linear AWQ ratio and relative output error,
per-layer block-output error).
"""
import argparse
import json
import math
import os
import sys
import time

os.environ.setdefault("USE_HUB_KERNELS", "NO")
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

sys.path.insert(0, "/SSD/actquant_rloop/work/search_tf5")
from quant.awq_utils.quantizer import pseudo_quantize_tensor  # noqa: E402
from quant.base import get_awq_calib_dataset  # noqa: E402
from quant.gptq import GPTQ_METHOD, Quantizer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--bits", type=int, required=True)
ap.add_argument("--model", default="/SSD/huggingface/Qwen/Qwen3.5-2B")
ap.add_argument("--nsamples", type=int, default=128)
ap.add_argument("--seqlen", type=int, default=2048)
ap.add_argument("--awq_nsamples", type=int, default=32, help="first N calibration sequences for the scale search")
ap.add_argument("--layers", type=int, default=None, help="only the first N layers (smoke)")
ap.add_argument("--outdir", default="/SSD/actquant_rloop/E-0061/qweights")
ap.add_argument("--meta", required=True)
ap.add_argument("--bs", type=int, default=8)
a = ap.parse_args()


class CapQ(Quantizer):
    # E-0080: records every group's (scale, zero) so that the integer codes can be stored
    def configure(self, *x, **k):
        super().configure(*x, **k); self.cap = []

    def find_params(self, x, weight=False):
        super().find_params(x, weight)
        if x.shape[1] == 128:
            self.cap.append((self.scale.view(-1).clone(), self.zero.view(-1).clone()))


packed = {}
G = 128
N_GRID = 20
KEEP_BF16 = ("linear_attn.in_proj_a", "linear_attn.in_proj_b")  # prereg r2
dev = "cuda:0"
t_start = time.time()


def log(*x):
    print(time.strftime("%H:%M:%S"), *x, flush=True)


from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="sdpa", device_map=dev)
model.eval()
model.config.use_cache = False
for p in model.parameters():
    p.requires_grad_(False)
layers = model.model.layers
NL = len(layers) if a.layers is None else a.layers

# ------------------------------------------------------------------ calibration set: pileval (AWQ default corpus)
blocks = get_awq_calib_dataset("pileval", tokenizer=tok, n_samples=4000, block_size=a.seqlen)
assert len(blocks) >= a.nsamples, (len(blocks), a.nsamples)
calib = torch.cat(blocks[:a.nsamples], 0)  # [N, T]
log("calib", tuple(calib.shape), "tokens", calib.numel())

# ------------------------------------------------------------------ layer-0 inputs and per-layer forward kwargs
inps = torch.zeros(a.nsamples, a.seqlen, model.config.hidden_size if hasattr(model.config, "hidden_size")
                   else model.config.text_config.hidden_size, dtype=torch.bfloat16, device=dev)
kw_of = {}


class Stop(Exception):
    pass


def make_pre(i):
    def pre(mod, args, kwargs):
        if i not in kw_of:
            kw = {k: v for k, v in kwargs.items() if k not in ("past_key_values", "use_cache", "cache_position")}
            kw_of[i] = kw
        if i == 0:
            pre.batch.append(args[0] if args else kwargs["hidden_states"])
            if a_only_first[0]:
                raise Stop
    pre.batch = []
    return pre


a_only_first = [False]
pres = [make_pre(i) for i in range(len(layers))]
hs = [layers[i].register_forward_pre_hook(pres[i], with_kwargs=True) for i in range(len(layers))]
with torch.no_grad():
    for j in range(0, a.nsamples, a.bs):
        a_only_first[0] = j > 0
        try:
            model(input_ids=calib[j:j + a.bs].to(dev), use_cache=False)
        except Stop:
            pass
for h in hs:
    h.remove()
inps = torch.cat(pres[0].batch, 0)
assert inps.shape[0] == a.nsamples
del pres
for i, kw in kw_of.items():
    if "hidden_states" in kw:
        kw.pop("hidden_states")
log("kwargs keys", {i: sorted(kw_of[i].keys()) for i in (0, 3)})


def kwargs_for(i, n):
    """The captured kwargs (batch a.bs) resized to batch n (position embeddings / masks are batch-broadcastable)."""
    out = {}
    for k, v in kw_of[i].items():
        if torch.is_tensor(v) and v.dim() >= 1 and v.shape[0] == a.bs and n != a.bs:
            v = v[:1].expand(n, *v.shape[1:])
        elif isinstance(v, tuple) and all(torch.is_tensor(t) for t in v):
            v = tuple(t[:1].expand(n, *t.shape[1:]) if t.shape[0] == a.bs and n != a.bs else t for t in v)
        out[k] = v
    return out


@torch.no_grad()
def run_layer(layer, i, x):
    outs = []
    for j in range(0, x.shape[0], a.bs):
        xb = x[j:j + a.bs]
        o = layer(xb, **kwargs_for(i, xb.shape[0]))
        outs.append(o[0] if isinstance(o, tuple) else o)
    return torch.cat(outs, 0)


def wq(W, bits):
    return pseudo_quantize_tensor(W, n_bit=bits, zero_point=True, q_group_size=G)


meta = dict(bits=a.bits, group=G, model=a.model, quantizer="AWQ scale search (n_grid 20, no clip) + GPTQ (asym, g128, "
            "percdamp 0.01, act_order False, static_groups False), sequential", calib="pileval (mit-han-lab/pile-val-"
            "backup validation, shuffle seed 42, lines <= 512 tokens, concatenated, cut into blocks)",
            nsamples=a.nsamples, seqlen=a.seqlen, calib_tokens=int(calib.numel()), awq_nsamples=a.awq_nsamples,
            awq_tokens=a.awq_nsamples * a.seqlen, keep_bf16=list(KEEP_BF16), prereg_rev="r2", layers={})
qweights = {}
for i in range(NL):
    t0 = time.time()
    layer = layers[i]
    kind = "gdn" if hasattr(layer, "linear_attn") else "attn"
    lins = {n: m for n, m in layer.named_modules() if isinstance(m, nn.Linear) and n not in KEEP_BF16}
    # 1) inputs of every linear + inputs / kwargs of the inspected modules (on the AWQ subset), Hessians on all
    feats, Hs, nH = {}, {n: None for n in lins}, {n: 0 for n in lins}
    insp = {"linear_attn": None, "self_attn": None, "mlp": None}
    insp_kw = {}
    insp_in = {k: [] for k in insp}
    cur = [0]

    def lin_hook(name):
        def f(m, inp, out):
            x = inp[0].reshape(-1, inp[0].shape[-1]).float()
            H = Hs[name]
            n_new = inp[0].shape[0]
            if H is None:
                H = torch.zeros(x.shape[1], x.shape[1], device=dev)
            H *= nH[name] / (nH[name] + n_new)
            nH[name] += n_new
            xs = math.sqrt(2 / nH[name]) * x
            H += xs.t() @ xs
            Hs[name] = H
            if cur[0] < a.awq_nsamples:
                feats.setdefault(name, []).append(inp[0].detach())
        return f

    def mod_hook(key):
        def f(m, args, kwargs):
            if cur[0] < a.awq_nsamples:
                x = args[0] if args else kwargs.get("hidden_states")
                insp_in[key].append(x.detach())
                if key not in insp_kw:
                    insp_kw[key] = {k: v for k, v in kwargs.items() if k != "hidden_states"}
        return f

    handles = [m.register_forward_hook(lin_hook(n)) for n, m in lins.items()]
    for key in insp:
        mod = getattr(layer, key, None)
        if mod is not None:
            handles.append(mod.register_forward_pre_hook(mod_hook(key), with_kwargs=True))
    with torch.no_grad():
        fp_out = []
        for j in range(0, a.nsamples, a.bs):
            cur[0] = j
            xb = inps[j:j + a.bs]
            o = layer(xb, **kwargs_for(i, xb.shape[0]))
            fp_out.append((o[0] if isinstance(o, tuple) else o))
        fp_out = torch.cat(fp_out, 0)
    for h in handles:
        h.remove()
    feats = {k: torch.cat(v, 0) for k, v in feats.items()}
    insp_in = {k: torch.cat(v, 0) for k, v in insp_in.items() if v}

    # 2) AWQ scale search per group
    if kind == "gdn":
        groups = [("ln1", "linear_attn", ["linear_attn.in_proj_qkv", "linear_attn.in_proj_z"])]
    else:
        groups = [("ln1", "self_attn", ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"])]
    groups += [("ln2", "mlp", ["mlp.gate_proj", "mlp.up_proj"]), ("up", "mlp.down_proj", ["mlp.down_proj"])]
    scales, ratios = {}, {}
    for gname, mname, names in groups:
        mod = layer.get_submodule(mname)
        if mname == "mlp.down_proj":
            x = feats["mlp.down_proj"]
            kw = {}
        else:
            x = insp_in[mname]
            kw = insp_kw.get(mname, {})

        @torch.no_grad()
        def fwd(xx):
            outs = []
            for j in range(0, xx.shape[0], a.bs):
                xb = xx[j:j + a.bs]
                kk = {}
                for k, v in kw.items():
                    if torch.is_tensor(v) and v.dim() >= 1 and v.shape[0] == a.bs and xb.shape[0] != a.bs:
                        v = v[:xb.shape[0]]
                    elif isinstance(v, tuple) and all(torch.is_tensor(t) for t in v):
                        v = tuple(t[:xb.shape[0]] if t.shape[0] == a.bs else t for t in v)
                    kk[k] = v
                o = mod(xb, **kk)
                outs.append(o[0] if isinstance(o, tuple) else o)
            return torch.cat(outs, 0)

        with torch.no_grad():
            org = fwd(x)
            x_max = feats[names[0]].abs().reshape(-1, feats[names[0]].shape[-1]).float().mean(0)
            orig_w = {n: lins[n].weight.data.clone() for n in names}
            best, best_r, best_s, hist = float("inf"), -1, None, []
            for r in range(N_GRID):
                ratio = r / N_GRID
                s = x_max.pow(ratio).clamp(min=1e-4).view(-1)
                s = s / (s.max() * s.min()).sqrt()
                for n in names:
                    W = orig_w[n].float()
                    lins[n].weight.data = (wq(W * s.view(1, -1), a.bits) / s.view(1, -1)).to(torch.bfloat16)
                out = fwd(x)
                loss = (org - out).float().pow(2).mean().item()
                hist.append(loss)
                if loss < best:
                    best, best_r, best_s = loss, ratio, s.clone()
            for n in names:
                lins[n].weight.data = orig_w[n]
        assert best_r >= 0 and not torch.isnan(best_s).any(), (gname, hist)
        for n in names:
            scales[n] = best_s
            ratios[n] = best_r
        del org, orig_w
    # 3) GPTQ on W diag(s) with H' = diag(1/s) H diag(1/s); W_eff = Q diag(1/s)
    rec = {}
    for n, m in lins.items():
        W0 = m.weight.data.clone()
        s = scales.get(n)
        H = Hs[n]
        if s is not None:
            m.weight.data = W0.float() * s.view(1, -1)
            H = H / (s.view(-1, 1) * s.view(1, -1))
        else:
            m.weight.data = W0.float()
        g = GPTQ_METHOD(m)
        g.H = H.clone()
        g.nsamples = nH[n]
        g.quantizer = CapQ()
        g.quantizer.configure(a.bits, perchannel=True, sym=False, mse=False)
        g.fasterquant(percdamp=0.01, groupsize=G, actorder=False, static_groups=False)
        Q = m.weight.data.float()
        Weff = (Q / s.view(1, -1)) if s is not None else Q
        sc, ze = (torch.stack([c[j] for c in g.quantizer.cap], 1) for j in (0, 1))      # [rows, n_groups]
        assert sc.shape[1] * 128 == Q.shape[1], (sc.shape, Q.shape)
        Qg = Q.view(Q.shape[0], -1, 128)
        cd = torch.round(Qg / sc[..., None]) + ze[..., None]
        assert torch.equal(sc[..., None] * (cd - ze[..., None]), Qg) and cd.min() >= 0 and cd.max() <= 15
        cd = cd.view_as(Q).to(torch.uint8)
        key = f"model.layers.{i}.{n}"
        packed.update({key + ".codes": (cd[:, ::2] | (cd[:, 1::2] << 4)).cpu().contiguous(), key + ".scale": sc.cpu().contiguous(),
                       key + ".zero": ze.to(torch.uint8).cpu().contiguous()})
        if s is not None:
            packed[key + ".col"] = s.float().cpu().contiguous()
        m.weight.data = Weff.to(torch.bfloat16)
        D = (m.weight.data.float() - W0.float())
        Hn = Hs[n]
        err = float(torch.einsum("ij,jk,ik->", D, Hn, D) / torch.einsum("ij,jk,ik->", W0.float(), Hn, W0.float()))
        # RTN at the same bits for comparison (no AWQ, no GPTQ)
        Dr = wq(W0.float(), a.bits) - W0.float()
        err_rtn = float(torch.einsum("ij,jk,ik->", Dr, Hn, Dr) / torch.einsum("ij,jk,ik->", W0.float(), Hn, W0.float()))
        rec[n] = dict(awq_ratio=ratios.get(n), rel_out_err=err, rel_out_err_rtn=err_rtn, shape=list(W0.shape))
        qweights[f"model.layers.{i}.{n}"] = m.weight.data.detach().cpu().contiguous()
        g.free()
        del g, H
    # 4) block output error (quantized layer vs BF16 layer on the same inputs) and next inputs
    q_out = run_layer(layer, i, inps)
    blk_err = float((q_out.float() - fp_out.float()).pow(2).sum() / fp_out.float().pow(2).sum())
    inps = q_out
    del fp_out, feats, insp_in, Hs
    torch.cuda.empty_cache()
    meta["layers"][i] = dict(kind=kind, sec=round(time.time() - t0, 1), block_rel_mse=blk_err, linears=rec)
    log(f"layer {i} {kind} {time.time() - t0:.1f}s block_rel_mse {blk_err:.4g}",
        {n.split(".")[-1]: (r["awq_ratio"], round(r["rel_out_err"], 5), round(r["rel_out_err_rtn"], 5))
         for n, r in rec.items()})

meta["sec_total"] = round(time.time() - t_start, 1)
os.makedirs(a.outdir, exist_ok=True)
from safetensors.torch import save_file  # noqa: E402

path = os.path.join(a.outdir, "w4packed.safetensors")
save_file(packed, path, metadata={"bits": str(a.bits), "n": str(len(qweights))})
# bit-for-bit comparison with the dequantized W4 file that E-0068 ran
from safetensors.torch import load_file  # noqa: E402
ref = load_file(os.path.join(os.environ["QW"], "w4.safetensors"))
neq = {k: int((ref[k] != v).sum()) for k, v in qweights.items()}
meta["vs_E0068_w4"] = dict(n_values=sum(v.numel() for v in qweights.values()), n_diff=sum(neq.values()),
                           tensors_diff=sum(x > 0 for x in neq.values()))
log("vs E-0068 w4.safetensors", meta["vs_E0068_w4"])
meta["path"] = path
meta["n_linears"] = len(qweights)
meta["bytes_file"] = os.path.getsize(path)
os.makedirs(os.path.dirname(a.meta), exist_ok=True)
json.dump(meta, open(a.meta, "w"), indent=1)
log("saved", path, len(qweights), "linears", f"{meta['sec_total']}s")
