"""kp358/chunk169.py (= kp355, last piece of one token counted) = E-0176/code/chunk169.py with the marked lines changed; loaded by kivi355.py only."""
"""E-0169 p1: the real 128-token chunk-to-decode path in the E-0126 engine (HF prefill, batch 1 per prompt). Import after engine98y / pre126 (arms126.add()).
Runtime switch CK['on'] (env E169_CHUNK=<piece tokens>, default 0 = the E-0168 whole-prompt path; the module can be switched in one process for the A/B checks).
(1) state: StateQuant's PureWrite is asked for pieces of E169_CHUNK tokens (Schedule(prefill=128, prompt_end=True)); at the end of every full piece the carried state is replaced by base.quantize(S) = the
    decoded codec state (reference fit under E168_REFFIT=1), as chunk163.py does with the packed engine; at the prompt end the usual end-of-prompt encode starts the queue (unchanged).
(2) K3 KV, as vllm111._kvq MODE 1 after every chunk: with chunk end e, token groups g < (e-1)//G - 1 are quantised (the last two groups stay bf16).  Attention of the chunk that starts at s therefore reads the
    K3 (engine codec: Hadamard-rotated, engine93hq.qpack / qunpack, group G) version of tokens [0, G*max(0,(s-1)//G-1)) and bf16 for the rest.  Rotation is orthonormal and symmetric: K^ = deq(q(K H)) H.
Batch 1 per prompt: the pieces of a row start at its own token 0 (left padding would move the piece grid per row)."""
import os, torch
import torch.nn.functional as F
CK = dict(on=int(os.environ.get('E169_CHUNK', '0')), w=int(os.environ.get('E169_KVW', '3')), dbg=False, rec=[], attn_calls=0, kvq_calls=0)   # E-0176: kvq_calls counts K3 quantisation of the prefill KV (must stay 0 for the bf16-KV arms)

from statequant.methods_ext.gga import PureWrite
import statequant.schedule as SCH
_init = PureWrite.__init__
_step = PureWrite.step


def _pw_init(self, *a, **kw):
    _init(self, *a, **kw)
    self.schedule = SCH.Schedule(prefill=int(os.environ.get('E169_CHUNK', '0')) or (1 << 30), decode=1, buffer_bits=0, prompt_end=True)


def _pw_step(self, ctx):
    T = ctx.pc.inputs()['k'].shape[1]
    if CK['on'] and T > 1 and not ctx.prompt_end:
        if ctx.start: self.layers.pop(ctx.layer, None)
        if self.layers.get(ctx.layer) is None:
            if os.environ.get('KX355') == 'state': return self.base.quantize(ctx.S_out, ctx.layer)      # the gate's control only: the rule before 12-31
            CK['exact355'] = CK.get('exact355', 0) + 1; n = CK.setdefault('np355', {}); n[ctx.layer] = n.get(ctx.layer, 0) + 1; return ctx.S_out      # step 355: the prompt's state goes on EXACT between its pieces, as in the model and in GGA+PW (2610.39931 B.4); it is coded once, at the prompt's end (_step below)
            if bool(ctx.hit.all()):
                O = self.base.quantize(ctx.S_out, ctx.layer)
                if CK['dbg']: CK['rec'].append((ctx.layer, ctx.S_out.detach().clone(), O.detach().clone()))
                return O
            return ctx.S_out
    if ctx.prompt_end and (T > 1 or CK.get('np355', {}).get(ctx.layer)):      # step 358: also a last piece of ONE token (prompt = 128 n + 1); the state was right there, its count was not
        x = ctx.S_out; y = _step(self, ctx); CK['ends355'] = CK.get('ends355', 0) + 1
        import sys
        d = sys.modules.get('d170'); n = CK.setdefault('np355', {}).pop(ctx.layer, 0)
        if d is not None and ctx.layer in d.TC: assert d.TC[ctx.layer] == 1 or os.environ.get('KX355') == 'state', ('encodes', d.TC[ctx.layer]); d.TC[ctx.layer] += n      # the counter goes on as the drivers want it (one a piece of 128: what joint138.py:235 sets for its exact rows)
        if CK.get('see355'): CK['see355']('S', ctx.layer, x, y)
        return y
    return _step(self, ctx)


if int(os.environ.get('E169_CHUNK', '0')):
    PureWrite.__init__ = _pw_init; PureWrite.step = _pw_step


def _install_attention():
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    prev = ALL_ATTENTION_FUNCTIONS['sdpa']
    if getattr(prev, '_e169', False): return
    import hyb93hp as HP, engine93hq as Q

    def fq(x, w):
        """x [1, nkv, n, D] bf16 (n multiple of G) -> K / V fake-quantised in the engine codec (rotated domain)."""
        raise NotImplementedError

    def fn(module, q, k, v, mask, scaling=None, **kw):
        if not CK['on'] or q.shape[2] <= 1 or q.shape[0] != 1: return prev(module, q, k, v, mask, scaling=scaling, **kw)
        C = CK['on']; G = HP.G; T = q.shape[2]; D = q.shape[3]; w = CK['w']; CK['attn_calls'] += 1
        nq = G * max(0, (T - 1) // G - 1)                             # tokens that are quantised at some chunk end before the last chunk
        Hm = HP.hadamard(D, q.device)
        Kq = Vq = None
        if nq and w < 16:
            CK['kvq_calls'] += 1
            Kr = (k[0, :, :nq].float() @ Hm).to(k.dtype); Vr = (v[0, :, :nq].float() @ Hm).to(v.dtype)       # [nkv, nq, D] rotated
            c, mx, mn = Q.qpack(Kr.transpose(1, 2).contiguous(), w); Kd = Q.qunpack(c, mx, mn, w).transpose(1, 2)
            c, mx, mn = Q.qpack(Vr.contiguous(), w); Vd = Q.qunpack(c, mx, mn, w)
            Kq = (Kd.float() @ Hm.T).to(k.dtype)[None]; Vq = (Vd.float() @ Hm.T).to(v.dtype)[None]
        outs = []
        for s in range(0, T, C):
            e = min(T, s + C); qt = G * max(0, (s - 1) // G - 1) if s > 0 else 0
            qt = min(qt, nq)
            if qt and Kq is not None: kk = torch.cat([Kq[:, :, :qt], k[:, :, qt:e]], 2); vv = torch.cat([Vq[:, :, :qt], v[:, :, qt:e]], 2)
            else: kk, vv = k[:, :, :e], v[:, :, :e]
            m = torch.arange(e, device=q.device)[None, :] <= (s + torch.arange(e - s, device=q.device))[:, None]
            outs.append(F.scaled_dot_product_attention(q[:, :, s:e], kk, vv, attn_mask=m, scale=scaling, enable_gqa=True))
        return torch.cat(outs, 2).transpose(1, 2).contiguous(), None
    fn._e169 = True
    ALL_ATTENTION_FUNCTIONS['sdpa'] = fn


_install_attention()
