import torch
class Proc:
    """After every forward call: the KV session (pad positions masked for K); prog: the one re-quantization at call s."""

    def __init__(self, sess, cache, pmask, prog=None):
        self.sess, self.cache, self.pmask, self.prog, self.n, self.switched = sess, cache, pmask, prog, 0, None

    def __call__(self, input_ids, scores):
        T = self.cache.layers[self.sess.att[0]].keys.shape[-2]; B = self.pmask.shape[0]
        v = torch.cat([self.pmask, torch.ones(B, T - self.pmask.shape[1], dtype=torch.bool, device=self.pmask.device)], 1)
        self.sess.after_forward(self.cache, v)
        if self.prog and self.n == self.prog['s']:           # call n produced generated token n+1; s tokens at KV4 -> switch now
            lo = int(self.prog['lo']); self.sess.kb = {i: lo for i in self.sess.att}; self.sess.vb = dict(self.sess.kb)
            self.sess.kv_done = {}; self.sess.quant_kv(self.cache, v); self.switched = dict(call=self.n, T=int(T))
        self.n += 1
        return scores


