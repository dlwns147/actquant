"""q9_export.py (E-0194 step 155): W4 "awqclipstd" of Qwen3.5-9B = a copy of E-0093/code/awqexport93.py (sha256 785ef046f9d46cea), which is E-0095 awqclip95.py --clip std:
same calibration text (pileval, 128 x 2048), AWQ scale search on the first 32, per-group asym clip (q / k / in_proj_qkv unclipped), g128, sequential, in_proj_a / b BF16.
The calibration / quantisation code is unchanged. Changed: (1) no --ref build exists; instead the files written are read back and checked (packed == dequantised checkpoint
bit for bit, by the formula of deq_w4_torch AND by the engine's Triton kernel engine93hq.deq_w4; every other tensor == the original); (2) next-token loss of the original
and of W4 on WikiText-2 test (not calibration text); (3) writes the full dequantised BF16 checkpoint (as E-0098 vllm98ck.py) and no decoder-only w4.safetensors
(disk; the 9B engine loads that checkpoint as M4B); (4) pileval is read from its arrow files (--pileval).
usage: q9_export.py --bits 4 --group 128 --clip std --model M --out DIR --pileval ARROWDIR --wikitext test.arrow [--layers N smoke: DIR/packed only]
       q9_export.py --loss_only M --wikitext test.arrow [--model ignored]     (loss of a checkpoint on the same text)"""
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
ap.add_argument("--bits", type=int, default=4)
ap.add_argument("--model", default="/SSD/huggingface/Qwen/Qwen3.5-2B")
ap.add_argument("--nsamples", type=int, default=128)
ap.add_argument("--seqlen", type=int, default=2048)
ap.add_argument("--awq_nsamples", type=int, default=32, help="first N calibration sequences for the scale search")
ap.add_argument("--layers", type=int, default=None, help="only the first N layers (smoke)")
ap.add_argument("--out", default=None)
ap.add_argument("--pileval", default=None)
ap.add_argument("--wikitext", required=True)
ap.add_argument("--eval_blocks", type=int, default=64)
ap.add_argument("--loss_only", default=None)
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--group", type=int, default=128)
ap.add_argument("--clip", choices=["none", "std", "all"], default="all", help="E-0086 switch: all = E-0081 (every linear clipped); std = released rule (q_proj, k_proj and the GDN fused in_proj_qkv not clipped); none = AWQ scale only")
ap.add_argument("--clip_layers_test", default=None)
a = ap.parse_args()
G = a.group
N_GRID = 20
STD_SKIP = ("q_proj", "k_proj", "in_proj_qkv")  # released auto_clip skips names with q_ / k_ / query / key / Wqkv; in_proj_qkv = GDN fused q,k,v (Wqkv analogue)
KEEP_BF16 = ("linear_attn.in_proj_a", "linear_attn.in_proj_b")  # prereg r2
dev = "cuda:0"
t_start = time.time()


def log(*x):
    print(time.strftime("%H:%M:%S"), *x, flush=True)


@torch.no_grad()
def wiki_loss(model, tok):
    """mean next-token cross-entropy (nats) over the first --eval_blocks blocks of --seqlen tokens of WikiText-2 test"""
    from datasets import Dataset
    ids = tok("".join(Dataset.from_file(a.wikitext)["text"]), add_special_tokens=False).input_ids
    nb = min(a.eval_blocks, len(ids) // a.seqlen)
    x = torch.tensor(ids[:nb * a.seqlen]).view(nb, a.seqlen)
    per = []
    for j in range(0, nb, 4):
        xb = x[j:j + 4].to(dev)
        h = model.model(input_ids=xb, use_cache=False).last_hidden_state
        for r in range(xb.shape[0]):
            t = 0.0
            for k in range(0, a.seqlen - 1, 256):
                n = min(256, a.seqlen - 1 - k)
                t += torch.nn.functional.cross_entropy(model.lm_head(h[r, k:k + n]).float(), xb[r, k + 1:k + 1 + n], reduction="sum").item()
            per.append(t / (a.seqlen - 1))
    return dict(loss=sum(per) / len(per), blocks=nb, seqlen=a.seqlen, tokens=nb * (a.seqlen - 1), per_block=per)


from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

if a.loss_only:
    tok = AutoTokenizer.from_pretrained(a.loss_only)
    model = AutoModelForCausalLM.from_pretrained(a.loss_only, dtype=torch.bfloat16, attn_implementation="sdpa", device_map=dev).eval()
    r = wiki_loss(model, tok)
    log("WIKILOSS", a.loss_only, f"{r['loss']:.5f} nats over {r['tokens']} tokens")
    sys.exit(0)
full = a.layers is None
os.makedirs(a.out, exist_ok=True)
a.export = os.path.join(a.out, "w4-awqclipstd-packed.safetensors")
FULL = os.path.join(a.out, "q35_9b_w4awqclipstd_bf16")
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="sdpa", device_map=dev)
model.eval()
model.config.use_cache = False
for p in model.parameters():
    p.requires_grad_(False)
layers = model.model.layers
NL = len(layers) if a.layers is None else a.layers

loss_fp = wiki_loss(model, tok) if full else None
if full:
    log("WIKILOSS original", f"{loss_fp['loss']:.5f}")
# ------------------------------------------------------------------ calibration set: pileval (AWQ default corpus)
import glob as _glob  # noqa: E402
import quant.base as QB  # noqa: E402
from datasets import Dataset as _DS, concatenate_datasets as _cat  # noqa: E402
_arrow = sorted(_glob.glob(os.path.join(a.pileval, "pile-val-backup-validation-*.arrow")))
assert len(_arrow) == 3, _arrow


class _Pile:
    def shuffle(self, seed):
        return _cat([_DS.from_file(f) for f in _arrow]).shuffle(seed=seed, keep_in_memory=True)


QB.load_dataset = lambda name, split=None: _Pile() if (name, split) == ("mit-han-lab/pile-val-backup", "validation") else None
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
EXP = {}
from safetensors import safe_open  # noqa: E402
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
loss_w4 = None
if full:
    loss_w4 = wiki_loss(model, tok)
    log("WIKILOSS w4", f"{loss_w4['loss']:.5f}", "original", f"{loss_fp['loss']:.5f}")
from safetensors.torch import save_file  # noqa: E402

save_file(EXP, a.export, metadata={"bits": str(a.bits), "group": str(G), "layout": "codes int32 8x4bit along in (shift 4j), scale fp32, zero uint8, sv fp32; W = bf16(((c - zero) * scale) / sv)"})
cnt = {}
for li, L in meta["layers"].items():
    for n, r in L["linears"].items():
        t = n.split(".")[-1]
        c = cnt.setdefault(t, dict(clipped=0, unclipped=0))
        c["clipped" if r["clipped"] else "unclipped"] += 1
meta.update(clip_counts_by_type=cnt, n_clipped=sum(c["clipped"] for c in cnt.values()), n_linears=len(qweights), export=a.export, export_bytes=os.path.getsize(a.export),
            wikitext_loss_original=loss_fp, wikitext_loss_w4=loss_w4)
json.dump(meta, open(os.path.join(a.out, "export_meta.json" if full else "smoke_meta.json"), "w"), indent=1)
log("clip counts by type", cnt, "n_clipped", meta["n_clipped"], "linears", len(qweights), "export bytes", meta["export_bytes"])
n_lin = len(qweights)
assert not full or n_lin == 200, n_lin
del model, layers, inps, q_out, EXP
import gc  # noqa: E402
gc.collect()
torch.cuda.empty_cache()

# ------------------------------------------------------------------ the dequantised checkpoint (E-0098 vllm98ck.py, weights from memory)
import shutil  # noqa: E402

if full:
    os.makedirs(FULL, exist_ok=True)
    idx = json.load(open(os.path.join(a.model, "model.safetensors.index.json")))["weight_map"]
    for f in os.listdir(a.model):
        if os.path.isfile(os.path.join(a.model, f)) and not f.endswith(".safetensors") and f != "model.safetensors.index.json":
            shutil.copyfile(os.path.join(a.model, f), os.path.join(FULL, f))
    PFX = "model.language_model."
    ck = {PFX + k[len("model."):] + ".weight": k for k in qweights}
    assert set(ck) <= set(idx), sorted(set(ck) - set(idx))[:5]
    shards = {}
    for k, f in idx.items():
        shards.setdefault(f, []).append(k)
    for f, keys in sorted(shards.items()):
        t = {}
        with safe_open(os.path.join(a.model, f), "pt", device="cpu") as h:
            for k in keys:
                x = h.get_tensor(k)
                if k in ck:
                    y = qweights[ck[k]]
                    assert y.shape == x.shape and y.dtype == x.dtype, (k, y.shape, x.shape, y.dtype, x.dtype)
                    x = y
                t[k] = x.contiguous()
        save_file(t, os.path.join(FULL, f), metadata={"format": "pt"})
        log("wrote", f, len(t))
        del t
    shutil.copyfile(os.path.join(a.model, "model.safetensors.index.json"), os.path.join(FULL, "model.safetensors.index.json"))
    json.dump(dict(src=a.model, packed=a.export, replaced=len(ck), kept=len(idx) - len(ck)), open(os.path.join(FULL, "q9_export.json"), "w"), indent=1)

# ------------------------------------------------------------------ check what is on disk: packed == dequantised, everything else == original
import engine93hq as Q  # noqa: E402

assert Q.TRITON, "the engine's Triton dequantiser is not in use"
bad, n_chk, n_val, other = [], 0, 0, 0


def same(x, y):
    return x.dtype == y.dtype and x.shape == y.shape and torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8))


def check(name, packed, ref):
    global n_chk, n_val
    c, sc, z, sv = (packed.get_tensor(f"{name}.{x}").to(dev) for x in ("codes", "scale", "zero", "sv"))
    nout, nin = ref.shape
    ref = ref.to(dev)
    for how, w in (("formula", Q.deq_w4_torch(c, sc, z, sv, nout, nin)), ("engine", Q.deq_w4(c, sc, z, sv, nout, nin))):
        d = int((w.view(torch.int16) != ref.view(torch.int16)).sum())
        if d:
            bad.append((name, how, d))
    n_chk += 1
    n_val += ref.numel()


with safe_open(a.export, "pt", device="cpu") as P:
    assert sorted({k.rsplit(".", 1)[0] for k in P.keys()}) == sorted(qweights)
    if full:
        out_idx = json.load(open(os.path.join(FULL, "model.safetensors.index.json")))["weight_map"]
        assert out_idx == idx
        for f, keys in sorted(shards.items()):
            with safe_open(os.path.join(FULL, f), "pt", device="cpu") as h, safe_open(os.path.join(a.model, f), "pt", device="cpu") as h0:
                assert sorted(h.keys()) == sorted(keys)
                for k in keys:
                    if k in ck:
                        check(ck[k], P, h.get_tensor(k))
                    else:
                        other += 1
                        if not same(h.get_tensor(k), h0.get_tensor(k)):
                            bad.append((k, "other tensor differs", 1))
    else:
        for k, w in qweights.items():
            check(k, P, w)
res = dict(n_linears=n_chk, values=n_val, other_tensors_equal_original=other, mismatches=bad)
json.dump(res, open(os.path.join(a.out, "check.json" if full else "smoke_check.json"), "w"), indent=1)
log("CHECK", "PASS" if not bad and n_chk == n_lin else "FAIL", "linears", n_chk, "values", n_val, "other tensors", other, "mismatches", len(bad), bad[:3])
log("done", f"{time.time() - t_start:.0f}s")
sys.exit(0 if not bad and n_chk == n_lin else 1)
