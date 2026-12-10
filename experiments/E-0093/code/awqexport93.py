"""E-0093 step 13 W4 export = E-0095 code/awqclip95.py (verbatim below, run with --clip std on Qwen3.5-4B = the "awqclipstd" build)
with two additions at step 3: (a) the codes / scale / zero of the final asym g128 quantizer and the AWQ column scale sv are kept
and written packed to --export (int32 words of 8 nibbles along the input dim, fp32 scale, uint8 zero, fp32 sv; sv = 1 where AWQ
has no scale); the dequantized form is computed from them with the same float ops and asserted equal to the build's own W_eff;
(b) every W_eff is compared bitwise with the E-0095 file --ref (the build that E-0095 evaluated); counts go to --export_meta.
The dequantized BF16 file is written only if some linear differs from --ref (then --outdir holds the rebuilt fake weights)."""
"""E-0076 awqclip76.py = E-0061 awqgptq61.py (below, same calibration text, scale search, groups, sequential order) with
step 3 replaced: no GPTQ; per-group MSE clipping search, i.e. search_tf5 quant/awq_utils/auto_clip.py
auto_clip_layer_asym (the released AWQ search in its asymmetric form: max and min shrunk together by 1 - i/20, i < 10,
512 subsampled tokens, per-group output MSE) on W diag(s) with inputs x / s, then the g-group asym pseudo-quantizer.
W_eff = Q(clip(W diag(s))) diag(s)^-1. Applied to every quantized linear (released AWQ skips q / k projections; the
prereg registers clipping without an exemption). --group sets the group size (128, or 32 for the W2 fallback).

Original docstring:
E-0061 step 1: AWQ scaling + GPTQ (group 128, asymmetric) on the decoder nn.Linear layers of Qwen3.5-2B: attention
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
from quant.awq_utils.auto_clip import auto_clip_layer_asym  # noqa: E402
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
ap.add_argument("--group", type=int, default=128)
ap.add_argument("--clip", choices=["none", "std", "all"], default="all", help="E-0086 switch: all = E-0081 (every linear clipped); std = released rule (q_proj, k_proj and the GDN fused in_proj_qkv not clipped); none = AWQ scale only")
ap.add_argument("--clip_layers_test", default=None)
ap.add_argument("--export", required=True)
ap.add_argument("--export_meta", required=True)
ap.add_argument("--ref", required=True)
a = ap.parse_args()
G = a.group
N_GRID = 20
STD_SKIP = ("q_proj", "k_proj", "in_proj_qkv")  # released auto_clip skips names with q_ / k_ / query / key / Wqkv; in_proj_qkv = GDN fused q,k,v (Wqkv analogue)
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


meta = dict(clip=a.clip, bits=a.bits, group=G, model=a.model, quantizer=f"AWQ scale search (n_grid 20) + per-group asym MSE clipping (n_grid 20, max_shrink 0.5), asym g{G}, "
            "no GPTQ, sequential", calib="pileval (mit-han-lab/pile-val-"
            "backup validation, shuffle seed 42, lines <= 512 tokens, concatenated, cut into blocks)",
            nsamples=a.nsamples, seqlen=a.seqlen, calib_tokens=int(calib.numel()), awq_nsamples=a.awq_nsamples,
            awq_tokens=a.awq_nsamples * a.seqlen, keep_bf16=list(KEEP_BF16), prereg_rev="r2", layers={})
qweights = {}
EXP, CMP = {}, {}
from safetensors import safe_open  # noqa: E402
REF = safe_open(a.ref, "pt", device="cpu")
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
    # 3) E-0076: clipping search on W diag(s) (inputs x / s), then asym group quantization; W_eff = Q diag(1/s)
    rec = {}
    for n, m in lins.items():
        W0 = m.weight.data.clone()
        s = scales.get(n)
        sv = s.float().view(-1) if s is not None else torch.ones(W0.shape[1], device=dev)
        Ws = W0.float() * sv.view(1, -1)
        Wg = Ws.reshape(Ws.shape[0], -1, G)
        skip = a.clip == "none" or (a.clip == "std" and n.split(".")[-1] in STD_SKIP)
        if skip:
            mx, mn = Wg.amax(-1, keepdim=True), Wg.amin(-1, keepdim=True)
        else:
            mx, mn = auto_clip_layer_asym(Ws.clone(), feats[n].float() / sv, n_bit=a.bits,
                                          q_config=dict(zero_point=True, q_group_size=G))
        shrink = ((mx - mn) / (Wg.amax(-1, keepdim=True) - Wg.amin(-1, keepdim=True)).clamp(min=1e-12)).flatten()
        clip_frac, clip_bound = float((shrink < 0.999).float().mean()), float((shrink < 0.56).float().mean())
        Q = wq(torch.clamp(Wg, mn, mx).reshape(Ws.shape), a.bits)
        # E-0093: codes of the same quantizer (pseudo_quantize_tensor's ops, line for line)
        wcl = torch.clamp(Wg, mn, mx).reshape(Ws.shape).reshape(-1, G)
        qmx, qmn = wcl.amax(dim=1, keepdim=True), wcl.amin(dim=1, keepdim=True)
        qsc = (qmx - qmn).clamp(min=1e-5) / (2 ** a.bits - 1)
        qz = (-torch.round(qmn / qsc)).clamp_(0, 2 ** a.bits - 1)
        qc = torch.clamp(torch.round(wcl / qsc) + qz, 0, 2 ** a.bits - 1)
        Q2 = ((qc - qz) * qsc).reshape(Ws.shape)
        assert torch.equal(Q2, Q), n
        nout_, nin_ = Ws.shape
        EXP[f"model.layers.{i}.{n}.codes"] = (qc.reshape(nout_, nin_ // 8, 8).to(torch.int32) << torch.arange(0, 32, 4, device=dev, dtype=torch.int32)).sum(-1, dtype=torch.int32).cpu()
        EXP[f"model.layers.{i}.{n}.scale"] = qsc.view(nout_, -1).contiguous().cpu()
        EXP[f"model.layers.{i}.{n}.zero"] = qz.view(nout_, -1).to(torch.uint8).contiguous().cpu()
        EXP[f"model.layers.{i}.{n}.sv"] = sv.contiguous().cpu()
        Q_noclip = wq(Ws, a.bits)
        Weff = Q / sv.view(1, -1)
        m.weight.data = Weff.to(torch.bfloat16)
        D = (m.weight.data.float() - W0.float())
        Hn = Hs[n]
        err = float(torch.einsum("ij,jk,ik->", D, Hn, D) / torch.einsum("ij,jk,ik->", W0.float(), Hn, W0.float()))
        # RTN at the same bits for comparison (no AWQ, no GPTQ)
        Dr = wq(W0.float(), a.bits) - W0.float()
        err_rtn = float(torch.einsum("ij,jk,ik->", Dr, Hn, Dr) / torch.einsum("ij,jk,ik->", W0.float(), Hn, W0.float()))
        Dn = Q_noclip / sv.view(1, -1) - W0.float()
        err_nc = float(torch.einsum("ij,jk,ik->", Dn, Hn, Dn) / torch.einsum("ij,jk,ik->", W0.float(), Hn, W0.float()))
        rec[n] = dict(clipped=not skip, awq_ratio=ratios.get(n), rel_out_err=err, rel_out_err_rtn=err_rtn, rel_out_err_awq_noclip=err_nc,
                      clip_frac=clip_frac, clip_at_bound_frac=clip_bound, clip_shrink_mean=float(shrink.mean()),
                      shape=list(W0.shape))
        qweights[f"model.layers.{i}.{n}"] = m.weight.data.detach().cpu().contiguous()
        assert torch.equal((Q2 / sv.view(1, -1)).to(torch.bfloat16), m.weight.data), n
        rt = REF.get_tensor(f"model.layers.{i}.{n}")
        CMP[f"model.layers.{i}.{n}"] = int((rt.view(torch.int16) != qweights[f"model.layers.{i}.{n}"].view(torch.int16)).sum())
    # 4) block output error (quantized layer vs BF16 layer on the same inputs) and next inputs
    q_out = run_layer(layer, i, inps)
    blk_err = float((q_out.float() - fp_out.float()).pow(2).sum() / fp_out.float().pow(2).sum())
    inps = q_out
    del fp_out, feats, insp_in, Hs
    torch.cuda.empty_cache()
    meta["layers"][i] = dict(kind=kind, sec=round(time.time() - t0, 1), block_rel_mse=blk_err, linears=rec)
    log(f"layer {i} {kind} {time.time() - t0:.1f}s block_rel_mse {blk_err:.4g}",
        {n.split(".")[-1]: (r["awq_ratio"], round(r["rel_out_err"], 5), round(r["rel_out_err_rtn"], 5), round(r["clip_frac"], 2))
         for n, r in rec.items()})

meta["sec_total"] = round(time.time() - t_start, 1)
os.makedirs(a.outdir, exist_ok=True)
from safetensors.torch import save_file  # noqa: E402

from safetensors.torch import save_file as _sf  # noqa: E402
os.makedirs(os.path.dirname(a.export), exist_ok=True)
_sf(EXP, a.export, metadata={"bits": str(a.bits), "group": str(G), "layout": "codes int32 8x4bit along in (shift 4j), scale fp32, zero uint8, sv fp32; W = bf16(((c - zero) * scale) / sv)"})
_nd = sum(v > 0 for v in CMP.values())
json.dump(dict(n_linears=len(CMP), linears_differ_vs_ref=int(_nd), values_differ_vs_ref=int(sum(CMP.values())), per_linear=CMP, ref=a.ref,
               export=a.export, export_bytes=os.path.getsize(a.export)), open(a.export_meta, "w"), indent=1)
log("export", a.export, "linears differing from ref", _nd)
if _nd == 0:
    log("rebuild identical to ref: dequantized BF16 file not written")
    sys.exit(0)
path = os.path.join(a.outdir, f"w{a.bits}{'' if a.layers is None else f'_L{a.layers}'}.safetensors")
save_file(qweights, path, metadata={"bits": str(a.bits), "n": str(len(qweights))})
meta["path"] = path
meta["n_linears"] = len(qweights)
meta["bytes_file"] = os.path.getsize(path)
os.makedirs(os.path.dirname(a.meta), exist_ok=True)
json.dump(meta, open(a.meta, "w"), indent=1)
log("saved", path, len(qweights), "linears", f"{meta['sec_total']}s")

# E-0095: per module type clip counts (sanity: the rule q_proj / k_proj / in_proj_qkv unclipped under --clip std; 0 clipped under none)
cnt = {}
for li, L in meta["layers"].items():
    for n, r in L["linears"].items():
        t = n.split(".")[-1]
        c = cnt.setdefault(t, dict(clipped=0, unclipped=0))
        c["clipped" if r["clipped"] else "unclipped"] += 1
meta["clip_counts_by_type"] = cnt
meta["n_clipped"] = sum(c["clipped"] for c in cnt.values())
json.dump(meta, open(a.meta, "w"), indent=1)
log("clip counts by type", cnt, "n_clipped", meta["n_clipped"])
