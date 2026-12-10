"""E-0061 shared code: cells, weight sets, the cache-quantization session (KIVI KV + S8 error-feedback state), byte
accounting. Task generators / answer rule / chunked prefill / answer() come from common59.py (a verbatim copy of
experiments/E-0059/code/common59.py, which itself carries E-0058's generator and locked rule).

Cache quantization (one rule for every task):
  KV   : KIVI fake quant on the 6 full-attention layers (E-0058 setting): K per-channel in groups of G=32 tokens, V
         per-token in groups of 32 channels, the last R=32 tokens BF16; K bits = V bits = the cell's KV bits. Applied
         after every forward call (prefill end = snapshot, then every decode step), only to groups that are complete.
         With left padding (GSM8K batches) the K group min / max ignore pad positions (masked); B=1 tasks have no pad.
  state: GDN recurrent state, E-0054 HybridQuant S8 + error feedback: hybridquant.quant.fake_quant with
         QuantSpec(8, group 128, asymmetric, error_feedback) along the last dim of S [B,H,dk,dv]; stored Q(S + r),
         r = (S + r) - Q(S + r) (fp32), r = 0 at the first store after the prefill. Applied once at the end of the
         prefill and after every later forward call (= hybridquant's store-time hook: chunked kernel inside a prefill
         call keeps full precision, only the stored state is rounded). Conv state BF16.
Long-context prefill (MK-NIAH, lookup): BF16 chunked prefill (1024-token calls, E-0059), then the snapshot. GSM8K: one
padded prefill call through model.generate (E-0054 harness), the session runs as a logits processor after every call.
WikiText PPL: 1024-token teacher-forced calls on the cache, the session after every call.
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common59 import decoder_layers, fq_asym, layer_kinds  # noqa: E402

sys.path.insert(0, "/SSD/actquant_rloop/E-0054/hybridquant/src")
from hybridquant.quant import QuantSpec, fake_quant  # noqa: E402

KV_G = KV_R = 32
STATE_SPEC = QuantSpec(8, 128, symmetric=False, stochastic=False, error_feedback=True)
QW = os.environ.get("QW", "/SSD/actquant_rloop/E-0061/qweights")
W_GROUP = 128
SKIP = ("lm_head", "embed", "visual", "mtp")
# prereg r2: GDN decay / beta gate projections stay BF16 in every weight set (AWQ+GPTQ and the RTN references); they are
# not "quantized linears" here, so byte_model counts them in the BF16 remainder (n_other).
KEEP_BF16 = ("linear_attn.in_proj_a", "linear_attn.in_proj_b")


# ------------------------------------------------------------------------------------------------------------ cells
def cell_list():
    """The 19 registered cells: W {16,4,3,2} (AWQ+GPTQ) x KV {16,4,3,2} with S8EF; W16/KV16 BF16 state (reference);
    RTN W3/KV16 and W4/KV16 (S8EF) references. name -> dict(w=bits, wq='awqgptq'|'rtn'|None, kv=bits, state='s8ef'|'bf16')."""
    cells = {"w16_kv16_bf16": dict(w=16, wq=None, kv=16, state="bf16")}
    for w in (16, 4, 3, 2):
        for kv in (16, 4, 3, 2):
            cells[f"w{w}_kv{kv}_s8ef"] = dict(w=w, wq=None if w == 16 else "awqgptq", kv=kv, state="s8ef")
    for w in (3, 4):
        cells[f"rtn{w}_kv16_s8ef"] = dict(w=w, wq="rtn", kv=16, state="s8ef")
    return cells


CELLS = cell_list()


def wkey(c):
    return "bf16" if c["w"] >= 16 else f"{c['wq']}{c['w']}"


# ------------------------------------------------------------------------------------------------------- weight sets
def linear_names(model):
    lname, layers = decoder_layers(model)
    return lname, [(n, m) for n, m in layers.named_modules()
                   if isinstance(m, torch.nn.Linear) and not any(x in n for x in SKIP)
                   and not any(n.endswith(x) for x in KEEP_BF16)]


class WeightSets:
    """BF16 originals + the AWQ+GPTQ weights (from results of awqgptq61.py) + RTN g128 copies, on the GPU; set(key)
    swaps the .data pointers of every decoder linear."""

    def __init__(self, model, keys, lazy=False):
        """lazy: hold at most one quantized set on the GPU (built at set(); for runners that visit sets in order)."""
        lname, lins = linear_names(model)
        self.mods = dict(lins)
        self.fp = {n: m.weight.data for n, m in self.mods.items()}
        self.sets = {"bf16": self.fp}
        self.dev = next(model.parameters()).device
        self.sha = {}
        self.lazy = lazy
        if not lazy:
            for k in keys:
                self._load(k)
        self.cur = "bf16"

    def _load(self, k):
        from safetensors.torch import load_file
        dev = self.dev
        if k == "bf16" or k in self.sets:
            return
        if k.startswith("rtn"):
            b = int(k[3:])
            self.sets[k] = {n: fq_asym(W, b, W_GROUP if W.shape[1] % W_GROUP == 0 else W.shape[1], -1)
                            for n, W in self.fp.items()}
        else:
            b = int(k[len("awqgptq"):])
            path = os.path.join(QW, f"w{b}.safetensors")
            sd = load_file(path, device=str(dev))
            # keys are model.layers.<i>.<sub>; local names are <i>.<sub> under the decoder ModuleList
            d = {}
            for n in self.fp:
                full = f"model.layers.{n}"
                assert full in sd, (full, list(sd)[:3])
                assert sd[full].shape == self.fp[n].shape
                d[n] = sd[full]
            self.sets[k] = d
            import hashlib
            self.sha[k] = hashlib.sha256(open(path, "rb").read(1 << 24)).hexdigest()[:16]

    def set(self, key):
        if key == self.cur:
            return
        if self.lazy:
            for n, m in self.mods.items():
                m.weight.data = self.fp[n]
            self.cur = "bf16"
            for k in [k for k in self.sets if k not in ("bf16", key)]:
                del self.sets[k]
            torch.cuda.empty_cache()
            self._load(key)
        for n, m in self.mods.items():
            m.weight.data = self.sets[key][n]
        self.cur = key

    def relerr(self, key):
        num = sum(float((self.sets[key][n].float() - self.fp[n].float()).pow(2).sum()) for n in self.mods)
        den = sum(float(self.fp[n].float().pow(2).sum()) for n in self.mods)
        return math.sqrt(num / den)


# ----------------------------------------------------------------------------------------------- cache quantization
def fq_masked(x, bits, group, dim, valid=None):
    """fq_asym along `dim` in groups of `group`, min / max over valid entries only (valid broadcastable to x; pad
    entries are returned unchanged). valid=None -> fq_asym exactly."""
    if valid is None or bool(valid.all()):
        return fq_asym(x, bits, group, dim)
    dt = x.dtype
    xt = x.float().movedim(dim, -1)
    vt = valid.expand_as(x).movedim(dim, -1)
    n = xt.shape[-1]
    g = min(group, n)
    shp = xt.shape
    xg = xt.reshape(*shp[:-1], n // g, g)
    vg = vt.reshape(*shp[:-1], n // g, g)
    mn = torch.where(vg, xg, torch.full_like(xg, float("inf"))).amin(-1, keepdim=True)
    mx = torch.where(vg, xg, torch.full_like(xg, float("-inf"))).amax(-1, keepdim=True)
    empty = ~vg.any(-1, keepdim=True)
    mn = torch.where(empty, torch.zeros_like(mn), mn)
    mx = torch.where(empty, torch.zeros_like(mx), mx)
    qmax = 2 ** bits - 1
    scale = ((mx - mn) / qmax).clamp_min(1e-10)
    q = torch.round((xg - mn) / scale).clamp_(0, qmax)
    out = torch.where(vg, q * scale + mn, xg).reshape(shp).movedim(-1, dim)
    return out.to(dt)


class Sess61:
    """Cache quantization session for one cell. after_forward(cache, valid) after every forward call."""

    def __init__(self, model, cell):
        self.model = model
        self.kinds = layer_kinds(model)
        self.att = [i for i, k in self.kinds.items() if k == "attention"]
        self.rec = [i for i, k in self.kinds.items() if k == "recurrent"]
        self.kv_bits = cell["kv"]
        self.state = cell["state"]
        self.kv_done = {}
        self.res = {}
        self.inited = False
        self.stats = {"state_relerr": {}, "kv_quant_tokens": 0, "state_stores": 0}

    def fork(self):
        s = copy.copy(self)
        s.kv_done = dict(self.kv_done)
        s.res = {k: v.clone() for k, v in self.res.items()}
        s.stats = copy.deepcopy(self.stats)
        return s

    @torch.no_grad()
    def quant_state(self, cache, record=False):
        if self.state != "s8ef":
            return
        for i in self.rec:
            lay = cache.layers[i]
            S = lay.recurrent_states[0]
            r = self.res.get(i) if self.inited else None
            x = S.float() if r is None else S.float() + r
            q = fake_quant(x.to(S.dtype), STATE_SPEC)
            self.res[i] = x - q.float()
            if record:
                self.stats["state_relerr"][i] = float((q.float() - S.float()).norm() / S.float().norm().clamp_min(1e-12))
            S.copy_(q)
        self.inited = True
        self.stats["state_stores"] += 1

    @torch.no_grad()
    def quant_kv(self, cache, valid=None):
        """valid: [B, T] bool over the cache positions (None = all valid)."""
        if not isinstance(self.kv_bits, dict) and self.kv_bits >= 16:
            return
        for i in self.att:
            b = self.kv_bits[i] if isinstance(self.kv_bits, dict) else self.kv_bits
            lay = cache.layers[i]
            K, V = lay.keys, lay.values  # [B, h, T, d]
            n = K.shape[-2]
            target = ((n - KV_R) // KV_G) * KV_G if n > KV_R else 0
            d0 = self.kv_done.get(i, 0)
            if target <= d0:
                continue
            vm = None if valid is None else valid[:, None, d0:target, None]
            K[:, :, d0:target] = fq_masked(K[:, :, d0:target], b, KV_G, -2, vm)
            V[:, :, d0:target] = fq_asym(V[:, :, d0:target], b, KV_G, -1)
            self.kv_done[i] = target
            self.stats["kv_quant_tokens"] += (target - d0) * (1 if i == self.att[0] else 0)

    def after_forward(self, cache, valid=None, record=False):
        self.quant_state(cache, record=record)
        self.quant_kv(cache, valid)

    @torch.no_grad()
    def step(self, ids, cache):
        out = self.model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
        self.after_forward(cache)
        return out.logits[:, -1].float()


# ----------------------------------------------------------------------------------------------------- byte account
def byte_model(model):
    cfg = getattr(model.config, "text_config", None) or model.config
    _, lins = linear_names(model)
    shapes = [tuple(m.weight.shape) for _, m in lins]
    n_lin = sum(r * c for r, c in shapes)
    n_all = sum(p.numel() for n, p in model.named_parameters() if "visual" not in n and "mtp" not in n)
    kinds = layer_kinds(model)
    n_att = sum(1 for k in kinds.values() if k == "attention")
    n_rec = sum(1 for k in kinds.values() if k == "recurrent")
    return dict(shapes=shapes, n_lin=n_lin, n_other=n_all - n_lin, n_att=n_att, n_rec=n_rec,
                kv_heads=cfg.num_key_value_heads, head_dim=cfg.head_dim, s_heads=cfg.linear_num_value_heads,
                dk=cfg.linear_key_head_dim, dv=cfg.linear_value_head_dim,
                conv_dim=2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim
                + cfg.linear_num_value_heads * cfg.linear_value_head_dim, conv_k=cfg.linear_conv_kernel_dim)


def cell_bytes(bm, cell, batch, seqlen):
    """Packing-formula estimates (not measured residency). Weights: b-bit codes + fp16 scale and zero per group of
    128 (decoder linears), other params (embedding = tied LM head, norms, conv, A_log, dt_bias) BF16. KV: per token
    and attention layer 2 x kv_heads x head_dim values; quantized tokens = complete groups before the last R: b-bit
    codes + fp16 scale / zero per group of 32 (K per channel over 32 tokens, V per token over 32 channels); the rest
    BF16. State: S8 g128 = 1 byte + 4 bytes per 128 values; the EF residual buffer (fp32 as implemented, 4 bytes per
    value) is listed separately; BF16 state = 2 bytes per value; conv state BF16."""
    w = cell["w"]
    if w >= 16:
        wb = bm["n_lin"] * 2
    else:
        wb = sum(r * (c * w / 8 + (c // W_GROUP) * 4) for r, c in bm["shapes"])
    w_other = bm["n_other"] * 2
    per_tok = bm["n_att"] * 2 * bm["kv_heads"] * bm["head_dim"]
    if cell["kv"] >= 16:
        kvb = per_tok * seqlen * 2
    else:
        nq = ((seqlen - KV_R) // KV_G) * KV_G if seqlen > KV_R else 0
        kvb = per_tok * (nq * (cell["kv"] / 8 + 4 / KV_G) + (seqlen - nq) * 2)
    kvb *= batch
    nS = bm["n_rec"] * bm["s_heads"] * bm["dk"] * bm["dv"]
    if cell["state"] == "s8ef":
        sb = nS * (1 + 4 / 128)
        ef = nS * 4
    else:
        sb, ef = nS * 2, 0
    conv = bm["n_rec"] * bm["conv_dim"] * (bm["conv_k"] - 1) * 2
    return dict(w_linear=wb, w_other=w_other, kv=kvb, state=sb * batch, state_ef_residual=ef * batch,
                conv=conv * batch, total_excl_ef=wb + w_other + kvb + (sb + conv) * batch,
                total_incl_ef=wb + w_other + kvb + (sb + conv + ef) * batch, note="packing-formula estimate")


REGIMES = {"1x32K": (1, 32768), "8x32K": (8, 32768), "64x4K": (64, 4096)}


def write_jsonl(path, rows, mode="a"):
    with open(path, mode) as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
