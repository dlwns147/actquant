"""Per-layer GPTQ lookup tables for mixed-precision W search (2026-10-05; user: on Gemma3 AWQ is worse than GPTQ ->
"use another quantizer using fp16 block input/outputs like GPTQv2").

Why a table. Standard (sequential) GPTQ feeds each block the output of the already-QUANTIZED previous blocks, so a
linear's result depends on every earlier layer's bits -- no table, one full GPTQ run per arch. A table needs each
linear's quantization to depend on its OWN bits only: 3 entries (2/3/4 bits) per linear per layer, any arch a lookup.

--calib_mode fp16in (default; meta quantizer 'gptq_fp16in'): ORIGINAL GPTQ (min ||W X - W^ X||, X = FP16 inputs) with
every block calibrated on the FULL-PRECISION output of the block before it and every linear on the FP16 intra-block
activations. This is NOT GPTQv2: GPTQv2's asymmetric term (quantized-path input vs FP input) is zero by construction,
so nothing corrects upstream quantization error -- fine at 4 bits, collapses at 3 / 2 bits (finding 218: Gemma-3-12B
wikitext2 W4 27.9 / W3 244 / W2 2244, FP16 25.0; Llama W2 17,125).

--calib_mode gptqv2 (2026-10-09; meta quantizer 'gptqv2_perbit', dirs *_gptqv2): GPTQv2 / GPTAQ asymmetric calibration, per bit
level. For the b-bit entry of every linear: X~ = its input on the QUANTIZED path where every upstream linear (earlier
blocks and the earlier linears of the same block, true-sequential order q/k/v -> o -> gate/up -> down) is at the same
b bits; target = W X on the FP path. min ||W^ X~ - W X||^2 = ||(W^ - W') X~||^2 + const with W' = W (X X~^T)(X~ X~^T)^-1
(the least-squares FP weight for the quantized inputs; the cross term vanishes; damped as W + W (C - H~)(H~ + d)^-1), so the solution is plain GPTQ on W'
with H~ = X~ X~^T -- exactly GPTQv2's objective. Uniform-b archs are calibrated exactly; a MIXED arch uses entries
whose upstream context assumed the same bits -- the approximation the check measures on mixed archs.

Algorithm per block: Hessians H = 2 X X^T / n of every linear over the calibration set (c4, 128 x 2048 by default),
then for each linear and bits b: GPTQ (asymmetric, group 128, static groups, act-order, damp 0.01) -> integer codes +
per-group scale / zero.

    build:  python -m quant.gptq_table build --model_path ... --model_name ... --out DIR [--layers a:b] [--calib_mode gptqv2]
    check:  python -m quant.gptq_table check --model_path ... --model_name ... --out DIR   (uniform + mixed wikitext2 PPL)

The evaluator picks a table up through the existing --w_method awq_table / --awq_table <dir> path: a table dir whose
meta.json says quantizer = 'gptq_fp16in' or 'gptqv2_perbit' is served by GPTQTableModel (every caller unchanged).

Layer file layer_<i>.pt: {'prefix': 'model.layers.<i>.', linear: {bits: {'q': uint8 [rows, cols] (original column
order), 'scale': fp16 [rows, n_groups], 'zero': fp16 [rows, n_groups]}}}. GPTQTableModel.build(arch_w) writes
(q - zero) * scale into each linear in place and restores the block's non-linear params (norms) from a copy taken at
construction."""
import argparse
import copy
import gc
import json
import os
import time

import torch
import torch.nn as nn

from .awq_utils.pre_quant import get_blocks, get_named_linears, move_embed
from .base import get_gptq_calib_dataset
from .gptq import Quantizer

LINEARS = ('self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj',
           'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj')


@torch.no_grad()
def gptq_codes(W, H, bits, groupsize=128, percdamp=.01, actorder=True, blocksize=128):
    """GPTQ with static groups (scales fixed per original-order group before quantizing, so act-order and groups
    combine exactly). Returns (codes uint8 [rows, cols] in ORIGINAL column order, scale, zero [rows, n_groups])."""
    W = W.float().clone(); H = H.clone()
    rows, cols = W.shape
    dead = torch.diag(H) == 0
    H[dead, dead] = 1; W[:, dead] = 0
    ng = (cols + groupsize - 1) // groupsize
    scale = torch.zeros(rows, ng, device=W.device); zero = torch.zeros(rows, ng, device=W.device)
    qz = Quantizer(); qz.configure(bits, perchannel=True, sym=False, mse=False)
    for g in range(ng):
        qz.find_params(W[:, g * groupsize:(g + 1) * groupsize], weight=True)
        scale[:, g] = qz.scale.flatten(); zero[:, g] = qz.zero.flatten()
    maxq = 2 ** bits - 1
    perm = torch.argsort(torch.diag(H), descending=True) if actorder else torch.arange(cols, device=W.device)
    W = W[:, perm]; H = H[perm][:, perm]
    damp = percdamp * torch.mean(torch.diag(H)); idx = torch.arange(cols, device=W.device)
    H[idx, idx] += damp
    H = torch.linalg.cholesky(H); H = torch.cholesky_inverse(H); Hinv = torch.linalg.cholesky(H, upper=True)
    gidx = perm // groupsize                                   # group of each permuted column
    Q = torch.zeros_like(W, dtype=torch.uint8)
    for i1 in range(0, cols, blocksize):
        i2 = min(i1 + blocksize, cols); W1 = W[:, i1:i2].clone(); Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            w = W1[:, i]; d = Hinv1[i, i]; g = gidx[i1 + i]
            q = torch.clamp(torch.round(w / scale[:, g]) + zero[:, g], 0, maxq)
            Q[:, i1 + i] = q.to(torch.uint8)
            err = (w - scale[:, g] * (q - zero[:, g])) / d
            W1[:, i:] -= err.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0)); Err1[:, i] = err
        W[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:])
    codes = torch.empty_like(Q); codes[:, perm] = Q
    return codes.cpu(), scale.half().cpu(), zero.half().cpu()


def dequant(e, groupsize=128):
    q, s, z = e['q'].float(), e['scale'].float(), e['zero'].float()
    s = s.repeat_interleave(groupsize, dim=1)[:, :q.shape[1]]; z = z.repeat_interleave(groupsize, dim=1)[:, :q.shape[1]]
    return (q - z) * s


def _load(args):
    from .gptq import GPTQ
    m = GPTQ(model_name=f'{args.model_path}/{args.model_name}', config=None, arch=None, device_map={'': 'cpu'},
             group_size=args.group_size, dtype=args.dtype)
    m.model.config.use_cache = False
    return m.model, m.tokenizer


@torch.no_grad()
def _calib_inputs(model, tok, args):
    samples = get_gptq_calib_dataset(data=args.calib_data, tokenizer=tok, n_samples=args.n_samples, seqlen=args.seqlen)
    layers = get_blocks(model); move_embed(model, 'cuda'); layers[0] = layers[0].to('cuda')
    inps, kw = [], {}

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__(); self.module = module

        def __getattr__(self, name):                     # the model may read layer attributes (gemma3: is_sliding, ...)
            try: return super().__getattr__(name)
            except AttributeError: return getattr(self._modules['module'], name)

        def forward(self, inp, *a, **k):
            inps.append(inp.cpu()); kw.update(k); raise ValueError
    layers[0] = Catcher(layers[0])
    for batch in samples:
        try: model(batch[0].to('cuda'))
        except ValueError: pass
    layers[0] = layers[0].module.cpu(); move_embed(model, 'cpu'); gc.collect(); torch.cuda.empty_cache()
    return torch.cat(inps, 0), kw


def _kw_to(kw, dev):
    out = {}
    for k, v in kw.items():
        if torch.is_tensor(v): out[k] = v.to(dev)
        elif isinstance(v, tuple) and all(torch.is_tensor(x) for x in v): out[k] = tuple(x.to(dev) for x in v)
        else: out[k] = v
    return out


@torch.no_grad()
def cmd_build(args):
    os.makedirs(args.out, exist_ok=True)
    meta = dict(quantizer='gptq_fp16in', model=args.model_name, bits=list(args.bits), group_size=args.group_size, calib=args.calib_data,
                n_samples=args.n_samples, seqlen=args.seqlen, actorder=True, static_groups=True, sym=False,
                percdamp=args.percdamp, block_inputs='fp16', torch=torch.__version__)
    mp = os.path.join(args.out, 'meta.json')
    if os.path.exists(mp): assert json.load(open(mp)) == meta, f'{mp} was built with other settings'
    else: json.dump(meta, open(mp, 'w'), indent=1)
    model, tok = _load(args)
    layers = get_blocks(model)
    a, b = (int(x) for x in args.layers.split(':')) if args.layers else (0, len(layers))
    inps, kw = _calib_inputs(model, tok, args)
    kw = _kw_to(kw, 'cuda')
    for i in range(b):
        layer = layers[i].cuda(); path = os.path.join(args.out, f'layer_{i:02d}.pt')
        named = get_named_linears(layer)
        H = {n: torch.zeros(named[n].in_features, named[n].in_features, device='cuda') for n in LINEARS} if a <= i and not os.path.exists(path) else None
        cnt = {'n': 0}

        def hook(m, x, y, name):
            X = x[0].reshape(-1, x[0].shape[-1]).float(); n = X.shape[0]
            H[name] *= cnt[name] / (cnt[name] + n); cnt[name] += n
            X = (2 / cnt[name]) ** 0.5 * X; H[name] += X.t() @ X
        if H is not None:
            for n in LINEARS: cnt[n] = 0
            hs = [named[n].register_forward_hook(lambda m, x, y, name=n: hook(m, x, y, name)) for n in LINEARS]
        nxt = []
        for j in range(0, inps.shape[0], args.chunk):           # FP block forward: Hessians + the next block's FP input
            nxt.append(layer(inps[j:j + args.chunk].cuda(), **kw)[0].cpu())
        inps = torch.cat(nxt, 0)
        if H is not None:
            for h in hs: h.remove()
            t0 = time.time(); ent = {'prefix': f'model.layers.{i}.'}
            for n in LINEARS:
                W = named[n].weight.data
                ent[n] = {}
                for bits in args.bits:
                    q, s, z = gptq_codes(W, H[n], bits, args.group_size, args.percdamp)
                    ent[n][bits] = {'q': q, 'scale': s, 'zero': z}
            torch.save(ent, path + '.tmp'); os.replace(path + '.tmp', path)
            print(f'[gptq_table] layer {i}: {time.time() - t0:.1f}s -> {path}', flush=True)
            del H
        layers[i] = layer.cpu(); gc.collect(); torch.cuda.empty_cache()


GROUPS = (('self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj'), ('self_attn.o_proj',),
          ('mlp.gate_proj', 'mlp.up_proj'), ('mlp.down_proj',))             # true-sequential order inside a block


@torch.no_grad()
def _v2_targets(W, C, Ht, percdamp):
    """W' = W + W (C - H~) (H~ + damp)^-1 = W (C + damp)(H~ + damp)^-1 (C = X^T X~, H~ = X~^T X~): the least-squares FP
    weight for the quantized-path inputs, damped so that W' = W exactly when X~ = X. (The first build used W C (H~ +
    damp)^-1: ridge-shrinks W in low-variance input directions even when X~ = X -> W4 got WORSE than plain GPTQ,
    Gemma 43.5 vs 27.9, Llama 8.13 vs 7.55; those tables are the *_v2perbit dirs, superseded by *_gptqv2.)"""
    Hd = Ht.clone(); dead = torch.diag(Hd) == 0; Hd[dead, dead] = 1
    idx = torch.arange(Hd.shape[0], device=Hd.device); Hd[idx, idx] += percdamp * torch.mean(torch.diag(Hd))
    L = torch.linalg.cholesky(Hd); W = W.float()
    return W + torch.cholesky_solve((W @ (C - Ht)).t(), L).t()                  # (Hd symmetric) -> W + W (C - H~) Hd^-1


@torch.no_grad()
def cmd_build_v2(args):
    """GPTQv2 per bit level (see the module docstring). Keeps one FP activation stream and one quantized stream per
    bit level; layers below --layers a are replayed from their saved entries (resume / sharding), never re-saved."""
    os.makedirs(args.out, exist_ok=True)
    meta = dict(quantizer='gptqv2_perbit', model=args.model_name, bits=list(args.bits), group_size=args.group_size, calib=args.calib_data,
                n_samples=args.n_samples, seqlen=args.seqlen, actorder=True, static_groups=True, sym=False,
                percdamp=args.percdamp, block_inputs='quantized path, same bits upstream; FP targets', target='W + W (C - H) Hd^-1',
                torch=torch.__version__)
    mp = os.path.join(args.out, 'meta.json')
    if os.path.exists(mp): assert json.load(open(mp)) == meta, f'{mp} was built with other settings'
    else: json.dump(meta, open(mp, 'w'), indent=1)
    model, tok = _load(args)
    layers = get_blocks(model)
    a, b = (int(x) for x in args.layers.split(':')) if args.layers else (0, len(layers))
    fp, kw = _calib_inputs(model, tok, args); kw = _kw_to(kw, 'cuda')
    qs = {bits: fp.clone() for bits in args.bits}                           # quantized-path streams
    for i in range(b):
        layer = layers[i].cuda(); path = os.path.join(args.out, f'layer_{i:02d}.pt'); t0 = time.time()
        have = torch.load(path) if os.path.exists(path) else None
        ent = {'prefix': f'model.layers.{i}.'}
        for bits in args.bits:
            ql = copy.deepcopy(layer); qn = get_named_linears(ql); fn = get_named_linears(layer)
            for grp in GROUPS:
                if have is not None:                                        # replay saved entries
                    for n in grp: qn[n].weight.data.copy_(dequant({k: v.cuda() for k, v in have[n][bits].items()}, args.group_size).to(qn[n].weight.dtype))
                    continue
                Ht = {n: torch.zeros(fn[n].in_features, fn[n].in_features, device='cuda') for n in grp}
                C = {n: torch.zeros_like(Ht[n]) for n in grp}; cap = {}
                def hk(tag):
                    def f(m, x, y, name): cap[(tag, name)] = x[0].reshape(-1, x[0].shape[-1]).float()
                    return f
                hs = [fn[n].register_forward_hook(lambda m, x, y, name=n: hk('fp')(m, x, y, name)) for n in grp[:1]]
                hs += [qn[n].register_forward_hook(lambda m, x, y, name=n: hk('q')(m, x, y, name)) for n in grp[:1]]
                ntok = 0
                for j in range(0, fp.shape[0], args.chunk):
                    layer(fp[j:j + args.chunk].cuda(), **kw); ql(qs[bits][j:j + args.chunk].cuda(), **kw)
                    X, Xt = cap[('fp', grp[0])], cap[('q', grp[0])]               # the linears of a group share one input
                    ntok += X.shape[0]
                    for n in grp: Ht[n] += Xt.t() @ Xt; C[n] += X.t() @ Xt
                    cap.clear()
                for h in hs: h.remove()
                for n in grp:
                    Wp = _v2_targets(fn[n].weight.data, C[n], Ht[n], args.percdamp)
                    q, s_, z = gptq_codes(Wp, 2 * Ht[n] / ntok, bits, args.group_size, args.percdamp)
                    ent.setdefault(n, {})[bits] = {'q': q, 'scale': s_, 'zero': z}
                    qn[n].weight.data.copy_(dequant(ent[n][bits], args.group_size).to(qn[n].weight.dtype).cuda())
                del Ht, C
            nxt = [ql(qs[bits][j:j + args.chunk].cuda(), **kw)[0].cpu() for j in range(0, fp.shape[0], args.chunk)]
            qs[bits] = torch.cat(nxt, 0); del ql; torch.cuda.empty_cache()
        fp = torch.cat([layer(fp[j:j + args.chunk].cuda(), **kw)[0].cpu() for j in range(0, fp.shape[0], args.chunk)], 0)
        if have is None and i >= a:
            torch.save(ent, path + '.tmp'); os.replace(path + '.tmp', path)
            print(f'[gptq_table v2] layer {i}: {time.time() - t0:.1f}s -> {path}', flush=True)
        elif have is None:
            print(f'[gptq_table v2] layer {i}: computed for the stream only ({time.time() - t0:.1f}s)', flush=True)
        layers[i] = layer.cpu(); gc.collect(); torch.cuda.empty_cache()


@torch.no_grad()
def cmd_build_v2mix(args):
    """GPTQv2 with the upstream context MARGINALISED over mixed-precision archs (2026-10-09, after the per-bit table:
    exact on uniform archs but poor on mixed ones, Llama mixed 3.0 bits 23.9 vs AWQ 11.9 -- a b-bit entry assumes
    every upstream linear is also at b bits, which a mixed arch never satisfies). Here every entry minimises
    sum_k ||W^ X~_k - W X||^2 over K random mixed contexts k (each upstream linear slot at 2/3/4 bits drawn with
    probabilities giving mean ~2.5 / 3.0 / 3.5 bits, fixed seed; upstream entries are this table's own final entries),
    i.e. GPTQ on W' = W + W (C - H~)(H~ + d)^-1 with C = sum_k X^T X~_k, H~ = sum_k X~_k^T X~_k. One (C, H~) per linear;
    the bits only enter the final GPTQ step. Same file format; meta quantizer 'gptqv2_mix'."""
    os.makedirs(args.out, exist_ok=True)
    meta = dict(quantizer='gptqv2_mix', model=args.model_name, bits=list(args.bits), group_size=args.group_size, calib=args.calib_data,
                n_samples=args.n_samples, seqlen=args.seqlen, actorder=True, static_groups=True, sym=False, percdamp=args.percdamp,
                block_inputs='quantized path, random mixed upstream contexts (mean 2.5/3.0/3.5 bits, seed 0); FP targets',
                target='W + W (C - H) Hd^-1', torch=torch.__version__)
    mp = os.path.join(args.out, 'meta.json')
    if os.path.exists(mp): assert json.load(open(mp)) == meta, f'{mp} was built with other settings'
    else: json.dump(meta, open(mp, 'w'), indent=1)
    model, tok = _load(args)
    layers = get_blocks(model); nL = len(layers)
    a, b = (int(x) for x in args.layers.split(':')) if args.layers else (0, nL)
    g = torch.Generator().manual_seed(0); ctx = []
    for mean in (2.5, 3.0, 3.5):                         # P(2), P(3), P(4) with the given mean, P(3) = 1/3
        p4 = (mean - 7 / 3) / 2; p2 = 2 / 3 - p4                      # mean = 2 p2 + 3 / 3 + 4 p4, p2 + p4 = 2 / 3
        ctx.append({n: [int(torch.multinomial(torch.tensor([p2, 1 / 3, p4]), 1, generator=g)) + 2 for _ in range(nL)] for n in LINEARS})
    fp, kw = _calib_inputs(model, tok, args); kw = _kw_to(kw, 'cuda')
    qs = [fp.clone() for _ in ctx]
    for i in range(b):
        layer = layers[i].cuda(); path = os.path.join(args.out, f'layer_{i:02d}.pt'); t0 = time.time()
        have = torch.load(path) if os.path.exists(path) else None
        ent = have if have is not None else {'prefix': f'model.layers.{i}.'}
        fn = get_named_linears(layer); qls = [copy.deepcopy(layer) for _ in ctx]; qns = [get_named_linears(q) for q in qls]
        for grp in GROUPS:
            if have is None:
                Ht = {n: torch.zeros(fn[n].in_features, fn[n].in_features, device='cuda') for n in grp}
                C = {n: torch.zeros_like(Ht[n]) for n in grp}; cap = {}
                def hk(tag):
                    def f(m, x, y): cap[tag] = x[0].reshape(-1, x[0].shape[-1]).float()
                    return f
                hs = [fn[grp[0]].register_forward_hook(hk('fp'))] + [qn[grp[0]].register_forward_hook(hk(k)) for k, qn in enumerate(qns)]
                ntok = 0
                for j in range(0, fp.shape[0], args.chunk):
                    layer(fp[j:j + args.chunk].cuda(), **kw); X = cap['fp']; ntok += X.shape[0]
                    for k, ql in enumerate(qls):
                        ql(qs[k][j:j + args.chunk].cuda(), **kw); Xt = cap[k]
                        for n in grp: Ht[n] += Xt.t() @ Xt; C[n] += X.t() @ Xt
                    cap.clear()
                for h in hs: h.remove()
                for n in grp:
                    Wp = _v2_targets(fn[n].weight.data, C[n], Ht[n], args.percdamp); ent[n] = {}
                    for bits in args.bits:
                        q, s_, z = gptq_codes(Wp, 2 * Ht[n] / ntok, bits, args.group_size, args.percdamp)
                        ent[n][bits] = {'q': q, 'scale': s_, 'zero': z}
                del Ht, C
            for k, qn in enumerate(qns):                 # context k: this group's linears at the context's bits
                for n in grp: qn[n].weight.data.copy_(dequant({t: v.cuda() for t, v in ent[n][ctx[k][n][i]].items()}, args.group_size).to(qn[n].weight.dtype))
        for k, ql in enumerate(qls):
            qs[k] = torch.cat([ql(qs[k][j:j + args.chunk].cuda(), **kw)[0].cpu() for j in range(0, fp.shape[0], args.chunk)], 0)
        del qls, qns; torch.cuda.empty_cache()
        fp = torch.cat([layer(fp[j:j + args.chunk].cuda(), **kw)[0].cpu() for j in range(0, fp.shape[0], args.chunk)], 0)
        if have is None and i >= a:
            torch.save(ent, path + '.tmp'); os.replace(path + '.tmp', path)
            print(f'[gptq_table v2mix] layer {i}: {time.time() - t0:.1f}s -> {path}', flush=True)
        layers[i] = layer.cpu(); gc.collect(); torch.cuda.empty_cache()


class GPTQTableModel:
    """Re-quantize a resident model for any W arch from the table (every linear is overwritten, so no master copy).
    The table (uint8 codes) is cached in pinned CPU memory and the selected bits are dequantized on the GPU."""

    def __init__(self, model, table_dir, group_size=128):
        self.model, self.dir, self.gs = model, table_dir, group_size
        self.layers = get_blocks(model); self.n = len(self.layers); self._ent = {}
        # the NON-linear block params (norms) are restored on every build: another table backend on the same model
        # (AWQ folds its scales into the layernorms) must not leak into a GPTQ build. Small (a few MB).
        lin = {f'{n}.weight' for n in LINEARS} | {f'{n}.bias' for n in LINEARS}
        self.rest = [{k: v.detach().clone() for k, v in l.state_dict().items() if k not in lin} for l in self.layers]

    def _e(self, i):
        if i not in self._ent:
            e = torch.load(os.path.join(self.dir, f'layer_{i:02d}.pt'))
            for n in LINEARS:
                for b in e[n]: e[n][b] = {k: v.pin_memory() for k, v in e[n][b].items()}
            self._ent[i] = e
        return self._ent[i]

    @torch.no_grad()
    def build(self, arch_w):
        for i, layer in enumerate(self.layers):
            sd = layer.state_dict()
            for k, v in self.rest[i].items(): sd[k].copy_(v)
            named = get_named_linears(layer); e = self._e(i)
            for n in LINEARS:
                t = e[n][int(arch_w[n][i])]
                dev = named[n].weight.device
                W = dequant({k: v.to(dev, non_blocking=True) for k, v in t.items()}, self.gs)
                named[n].weight.data.copy_(W.to(named[n].weight.dtype))
        return self.model


@torch.no_grad()
def cmd_check(args):
    """uniform 2/3/4-bit wikitext2 PPL of the table model (sanity vs FP16 and vs sequential GPTQ / AWQ)."""
    import math
    from utils.data import get_loader
    model, tok = _load(args); model = model.cuda()
    atm = None
    if args.awq_dir:                                    # AWQ table on the same model (its FP master is taken NOW, before
        from .awq_table import AWQTableModel             # the GPTQ table overwrites the linears)
        atm = AWQTableModel(model, args.awq_dir, {'zero_point': True, 'q_group_size': args.group_size}, clip_asym=True)
    tm = GPTQTableModel(model, args.out, args.group_size); n = tm.n
    loader = get_loader('wikitext2', train=False, tokenizer=tok, seqlen=2048)

    def ppl():
        nll, cnt = 0.0, 0
        for batch in loader:
            ids = (batch[0] if isinstance(batch, (list, tuple)) else batch).cuda()
            with torch.no_grad(): loss = model(ids, labels=ids).loss
            nll += loss.item() * (ids.shape[1] - 1); cnt += ids.shape[1] - 1
        return math.exp(nll / cnt)
    tag = json.load(open(os.path.join(args.out, 'meta.json'))).get('quantizer', 'gptq_fp16in')
    print(f'[gptq_table] FP16: wikitext2 ppl {ppl():.3f}', flush=True)
    archs = [(f'uniform W{b}', {k: [b] * n for k in LINEARS}) for b in args.bits]
    g = torch.Generator().manual_seed(0)                 # mixed archs (fixed seed): every linear slot 2/3/4 at random
    for mb in (3.0, 3.5):                                # with P(4) chosen so the mean is about mb bits
        p4 = (mb - 2) / 2
        archs.append((f'mixed ~{mb} bits', {k: [int(2 + 2 * (torch.rand(1, generator=g).item() < p4)) if torch.rand(1, generator=g).item() < .5
                                                else 3 for _ in range(n)] for k in LINEARS}))
    for name, arch in archs:
        mb_ = sum(sum(v) for v in arch.values()) / sum(len(v) for v in arch.values())
        name = name if name.startswith('uniform') else f'mixed {mb_:.2f} b'
        tm.build(arch); print(f'[gptq_table] {name:16s} {tag} table: wikitext2 ppl {ppl():.3f}', flush=True)
        if atm is not None:
            atm.build(arch); print(f'[gptq_table] {name:16s} AWQ table:      wikitext2 ppl {ppl():.3f}', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['build', 'check'])
    p.add_argument('--model_path', required=True); p.add_argument('--model_name', required=True)
    p.add_argument('--out', required=True); p.add_argument('--layers', default='')
    p.add_argument('--bits', type=int, nargs='+', default=[2, 3, 4]); p.add_argument('--group_size', type=int, default=128)
    p.add_argument('--calib_data', default='c4'); p.add_argument('--n_samples', type=int, default=128)
    p.add_argument('--seqlen', type=int, default=2048); p.add_argument('--percdamp', type=float, default=.01)
    p.add_argument('--chunk', type=int, default=4); p.add_argument('--dtype', default='bfloat16')
    p.add_argument('--awq_dir', default='', help='check: also the AWQ table at this dir, same model')
    p.add_argument('--calib_mode', default='fp16in', choices=['fp16in', 'gptqv2', 'gptqv2mix'])
    a = p.parse_args()
    B = {'fp16in': cmd_build, 'gptqv2': cmd_build_v2, 'gptqv2mix': cmd_build_v2mix}[a.calib_mode]
    {'build': B, 'check': cmd_check}[a.cmd](a)
