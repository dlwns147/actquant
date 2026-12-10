"""E-0092 KIVI fake-quant KV for vLLM (runs in /SSD/actquant_rloop/venv_vllm).

Reproduces the project's KIVIFakeCache + kv_rotation rules (search_tf5/model/KIVICache.py, model/kv_rotation.py,
quant/kivi_utils/new_pack.fake_quant; the decode rules E-0085's engine85 replicates):
  * Hadamard rotation around every fake_quant (parts='kv'): out = fq(x @ H) @ H.T, H = Sylvester / sqrt(D) in bf16.
  * K, 'channel' scheme: positions are grouped in residual blocks of R = 128 from position 0. A block is
    fake-quantized (groups of k_group_size tokens, min / max per channel) right after the forward in which its last
    token was written (prefill: every full block of the prompt; decode: when len % 128 == 0). Block 0 keeps its first
    ceil(SINK / g) * g tokens FP (attention sink SINK = 8, excluded from groups).
  * V, 'token' scheme: position p is fake-quantized (groups of v_group_size channels) right after the forward in
    which position p + R was written, i.e. it stays FP while it is among the last R = 128 tokens; p < SINK stays FP.
  * bits 16 in a mixed arch: like the project cache, fake_quant still runs with max_int 65535 (q16=True, near
    identity); an all-16 arch (fp16 arm) is run with the hook off, as E-0085's engine does.
Implementation in vLLM: the attention impl's forward is wrapped; after the original forward (vLLM has already written
the new tokens' FP K / V into the paged cache and attended over them), the positions that just became eligible are
gathered from the paged cache, fake-quantized and written back in place. So the current step attends FP (as the HF
cache does: the prefill attends FP K / V, decode tokens attend their own FP key), later steps read quantized values.
Not supported: ThinK pruning masks (p arch), chunked prefill (a chunk would read earlier chunks quantized), prefix
caching; the runner disables both. A preempted-and-recomputed request is re-prefilled (attends FP once).
"""
import math
import os
import re

import torch

R, SINK = 128, 8
CFG = {'on': False, 'q16': True, 'compile': os.environ.get('E92_COMPILE', '0') == '1', 'kb': None, 'kg': None, 'vb': None, 'vg': None, 'rotate': True}
_H = {}
_STEP = {'key': None, 'val': None}
STATS = {'steps': 0, 'v_tok': 0, 'k_blk': 0, 'prefill_tok': 0}


def hadamard(n, device, dtype):
    key = (n, str(device), dtype)
    if key not in _H:
        h = torch.ones(1, 1, dtype=torch.float32)
        while h.shape[0] < n:
            h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
        _H[key] = (h / math.sqrt(n)).to(device=device, dtype=dtype)
    return _H[key]


def fake_quant_plain(inp, group_size, bits, along):
    """Verbatim arithmetic of quant/kivi_utils/new_pack.fake_quant (no attention_mask)."""
    shape = inp.shape
    B, nh, T, D = shape
    max_int = 2 ** bits - 1
    if along == 'channel':
        assert T % group_size == 0
        data = inp.view(B, nh, T // group_size, group_size, D)
        mn = torch.min(data, dim=-2, keepdim=True)[0]
        mx = torch.max(data, dim=-2, keepdim=True)[0]
    else:
        assert D % group_size == 0
        data = inp.view(shape[:-1] + (D // group_size, group_size))
        mn = torch.min(data, dim=-1, keepdim=True)[0]
        mx = torch.max(data, dim=-1, keepdim=True)[0]
    scale = (mx - mn) / max_int
    data = data - mn
    data.div_(scale + 1e-7)
    data = data.clamp_(min=0).clamp_(max=max_int).round_()
    data = data * scale + mn
    return data.view(shape)


def _fq_rot(inp, H, group_size, bits, along):
    return fake_quant_plain(inp @ H, group_size, bits, along) @ H.T


_FQC = {}


def fake_quant(inp, group_size, bits, along):
    if not CFG['rotate']:
        return fake_quant_plain(inp, group_size, bits, along)
    H = hadamard(inp.shape[-1], inp.device, inp.dtype)
    if CFG['compile']:                     # E92_COMPILE=1: inductor with eager bf16 rounding emulated (checked by test_hook)
        if 'f' not in _FQC:
            import torch._inductor.config as IC
            IC.emulate_precision_casts = True
            _FQC['f'] = torch.compile(_fq_rot, dynamic=True)
        return _FQC['f'](inp, H, group_size, bits, along)
    return _fq_rot(inp, H, group_size, bits, along)


def configure(arch_q=None, n_layers=36, kv=None, rotate=True):
    """arch_q: the project arch's 'q' dict ({'k': [[bits, gs], ...], 'v': [...]}); or kv=(kbits, vbits) uniform, gs 128."""
    if arch_q is None:
        arch_q = dict(k=[[kv[0], 128]] * n_layers, v=[[kv[1], 128]] * n_layers)
    CFG.update(on=True, rotate=rotate, kb=[int(b) for b, _ in arch_q['k']], kg=[int(g) for _, g in arch_q['k']],
               vb=[int(b) for b, _ in arch_q['v']], vg=[int(g) for _, g in arch_q['v']])


def step_index(qsl, seq_lens, block_table, n_tok, bs):
    """Per forward step (shared by all layers): (block, offset) of the V tokens and K blocks that become eligible, and
    the K-block rows that are block 0 (None if none). One host sync per step (nonzero).
    qsl: query_start_loc (>= nreq + 1), seq_lens (>= nreq), block_table (nreq, max_blocks); n_tok real tokens."""
    dev = seq_lens.device
    tok = torch.arange(n_tok, device=dev)
    nreq = seq_lens.shape[0]
    qs = qsl[:nreq + 1].long()
    ql = qs[1:] - qs[:-1]
    ctx = seq_lens[:nreq].long() - ql
    r = torch.searchsorted(qs[1:].contiguous(), tok, right=True)
    pos = ctx[r] + tok - qs[r]
    bt = block_table.long()
    vsel = torch.nonzero(pos - R >= SINK)[:, 0]
    ksel = torch.nonzero((pos + 1) % R == 0)[:, 0]
    vp = pos[vsel] - R; vr = r[vsel]
    v_b, v_o = bt[vr, vp // bs], vp % bs
    kstart = pos[ksel] - R + 1
    kp = kstart[:, None] + torch.arange(R, device=dev)[None]
    k_b, k_o = bt[r[ksel][:, None].expand_as(kp), kp // bs], kp % bs
    first = kstart == 0
    hs = torch.stack([first.any().long(), (ql * (ql > 1)).sum()]).tolist()
    STATS['prefill_tok'] += hs[1]                                # tokens of multi-token (prefill / recompute) queries
    return v_b, v_o, k_b, k_o, (first if hs[0] else None)


def quantize_layer(l, key_cache, value_cache, idx, bs=None):
    """key_cache / value_cache: (num_blocks, block_size, H, D) views; idx = step_index output."""
    v_b, v_o, k_b, k_o, first = idx
    vb, vg, kb, kg = CFG['vb'][l], CFG['vg'][l], CFG['kb'][l], CFG['kg'][l]
    if (vb < 16 or CFG['q16']) and v_b.numel():
        x = value_cache[v_b, v_o]                                 # (N, H, D)
        value_cache[v_b, v_o] = fake_quant(x[:, :, None].contiguous(), vg, vb, 'token')[:, :, 0]
    if (kb < 16 or CFG['q16']) and k_b.numel():
        x = key_cache[k_b, k_o].transpose(1, 2).contiguous()      # (M, H, R, D)
        y = fake_quant(x, kg, kb, 'channel')
        if first is not None:
            f = -(-SINK // kg) * kg
            y[first, :, :f] = x[first, :, :f]
        key_cache[k_b, k_o] = y.transpose(1, 2)


def layer_index(layer):
    return int(re.search(r'layers\.(\d+)\.', layer.layer_name).group(1))


def install_vllm(backend='TRITON_ATTN'):
    """Wrap the backend impl's forward (in-process engine: VLLM_ENABLE_V1_MULTIPROCESSING=0). Both backends store the
    paged cache as (num_blocks, H, block, 2 * D) and split it the same way. FLASH_ATTN does not run here: its FA2 binary
    ships only PTX for sm_120 that the CUDA 13.0 driver (580.178) cannot JIT (cudaErrorUnsupportedPtxVersion)."""
    if backend == 'FLASH_ATTN':
        from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl as Impl
    else:
        from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl as Impl
    if getattr(Impl.forward, '_e92', False):
        return
    orig = Impl.forward

    def forward(self, layer, query, key, value, kv_cache, attn_metadata, output, *a, **kw):
        out = orig(self, layer, query, key, value, kv_cache, attn_metadata, output, *a, **kw)
        if attn_metadata is None or not CFG['on']:
            return out
        kc, vc = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
        bs = kc.shape[1]
        from vllm.forward_context import get_forward_context
        fc = get_forward_context()                               # a new object per model forward
        if _STEP['key'] is None or _STEP['key'][0] is not fc or _STEP['key'][1] is not attn_metadata:
            _STEP['key'] = (fc, attn_metadata)                   # strong refs: ids cannot be reused while cached
            _STEP['val'] = step_index(attn_metadata.query_start_loc, attn_metadata.seq_lens, attn_metadata.block_table,
                                      attn_metadata.num_actual_tokens, bs)
            STATS['steps'] += 1; STATS['v_tok'] += int(_STEP['val'][0].numel()); STATS['k_blk'] += int(_STEP['val'][2].shape[0])
        quantize_layer(layer_index(layer), kc, vc, _STEP['val'], bs)
        return out
    forward._e92 = True
    Impl.forward = forward
