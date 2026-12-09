"""KV session of E-0078: KIVI (e61.Sess61: K per channel / V per token, groups of 32, last 32 tokens BF16), optionally
one whole-cache re-quantization KV4 -> KV2 at the call where the cache holds prompt + T_s generated tokens. Also packs a
sequence's real cache into bytes (codes bit-packed + fp16 scale + fp16 zero per group of 32 + BF16 window)."""
import torch
import arms as A
from e61 import KV_G, KV_R, fq_asym, fq_masked


def shrink(sess, cache, valid, bits=2):
    """Re-quantize every complete group that the session holds (from the STORED values), once."""
    sess.kv_bits = bits
    sess.kv_done = {}
    sess.quant_kv(cache, valid)


@torch.no_grad()
def pack_bytes(sess, cache, row):
    """Packed bytes of one sequence (cache row) over all attention layers, and the max reconstruction error."""
    b = sess.kv_bits; tot = dict(codes=0, scales=0, fp_window=0, values=0); worst = 0.0
    for i in sess.att:
        n = sess.kv_done.get(i, 0)
        for x, dim in ((cache.layers[i].keys, -2), (cache.layers[i].values, -1)):
            x = x[row:row + 1]
            q, fp = x[:, :, :n], x[:, :, n:]
            tot["fp_window"] += fp.numel() * 2; tot["values"] += x.numel()
            if n == 0:
                continue
            g = q.float().movedim(dim, -1); g = g.reshape(*g.shape[:-1], -1, KV_G)
            mn, mx = g.amin(-1, keepdim=True), g.amax(-1, keepdim=True)
            s = ((mx - mn) / (2 ** b - 1)).clamp_min(1e-10)
            c = torch.round((g - mn) / s).clamp_(0, 2 ** b - 1)
            worst = max(worst, float(((c * s + mn) - g).abs().max() / g.abs().max()))
            for z in torch.split(c.reshape(-1), 1 << 22):
                tot["codes"] += A.bitpack(z, b)[0].numel()
            tot["scales"] += s.half().numel() * 2 + mn.half().numel() * 2
    tot["bytes"] = tot["codes"] + tot["scales"] + tot["fp_window"]
    tot.update(bits=b, T=int(cache.layers[sess.att[0]].keys.shape[-2]), recon_relerr=worst)
    return tot


class KVProc:
    """Logits processor: the session after every forward call; at call T_s (cache = prompt + T_s generated tokens) the
    shrink (prog arm only). Call n produces token n+1, so a problem with n_tokens > T_s is unfinished at T_s."""

    def __init__(self, sess, cache, pmask, ts, cap, prog):
        self.sess, self.cache, self.pmask, self.ts, self.cap, self.prog = sess, cache, pmask, ts, cap, prog
        self.n = 0
        self.row = int(pmask.sum(1).argmax())          # the longest prompt: no padding
        self.bytes = {"prompt_len": int(pmask.shape[1])}

    def valid(self):
        T = self.cache.layers[self.sess.att[0]].keys.shape[-2]
        B = self.pmask.shape[0]
        assert T == self.pmask.shape[1] + self.n
        return torch.cat([self.pmask, torch.ones(B, T - self.pmask.shape[1], dtype=torch.bool,
                                                 device=self.pmask.device)], 1)

    def __call__(self, input_ids, scores):
        v = self.valid()
        self.sess.after_forward(self.cache, v)
        if self.n == self.ts:
            self.bytes["at_Ts"] = pack_bytes(self.sess, self.cache, self.row)
            if self.prog:
                shrink(self.sess, self.cache, v)
                self.bytes["after_shrink"] = pack_bytes(self.sess, self.cache, self.row)
        if self.n == self.cap - 1:
            self.bytes["at_cap"] = pack_bytes(self.sess, self.cache, self.row)
        self.n += 1
        return scores
