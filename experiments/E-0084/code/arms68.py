"""E-0084 arms a0-a6 on Qwen3.5-4B (prereg "Arms"). Every arm = weights x KV x GDN-state rule:

  a0  BF16 weights | BF16 KV                                   | FP32 state (native: the GDN kernels keep S in fp32)
  a1  BF16 weights | HybridQuant KV4 (asym int4, per-token g128 | HybridQuant S8EF (int8 g128 asym + fp32 error-feedback
                   |   along head_dim, at write time)          |   residual), E-0054 port: hybridquant.hooks.quantized_cache
                   |                                           |   = HybridQuantConfig.uniform(4, 8, state_error_feedback)
  a2  AWQ+GPTQ W4  | KIVI KV4 (K per-channel / V per-token,    | S8EF (same QuantSpec as a1, e61.Sess61 after every
      g128         |   groups of 32, last 32 tokens BF16)      |   forward call)
  a3  W4           | KIVI KV2                                  | S8EF
  a4  W4           | KIVI KV4                                  | PACE-4/8 (E-0064 arms.pace48_int8buf: statequant pace48,
                   |                                           |   int8 k/v decode buffer; calibrated on this arm's W4 model)
  a5  W4           | KIVI KV4                                  | FP32 state (native)
  a6  AWQ+GPTQ W3  | KIVI KV4                                  | S8EF
Weights: E-0061's AWQ+GPTQ pipeline (code/awqgptq61.py, verbatim) run on 4B -> $QW/w{4,3}.safetensors (dequantized BF16
values of every decoder linear except the GDN gates in_proj_a / in_proj_b; norms, conv, embeddings / tied LM head BF16).
Swapped in with e61.WeightSets; the BF16 originals are released after the swap (one weight copy on the GPU).

Runtime contexts (one per generation / sequence): ArmRuntime.begin(...) -> (cache, logits processors, context manager)
for model.generate (GSM8K); ArmRuntime.lc_* for the chunked long-context path (lc68.py)."""
from __future__ import annotations

import contextlib

import torch

ARMS = {
    "a0": dict(w=16, kv="bf16", kvb=16, state="fp32"),
    "a1": dict(w=16, kv="hq", kvb=4, state="s8ef_hq"),
    "a2": dict(w=4, kv="kivi", kvb=4, state="s8ef"),
    "a3": dict(w=4, kv="kivi", kvb=2, state="s8ef"),
    "a4": dict(w=4, kv="kivi", kvb=4, state="pace48"),
    "a5": dict(w=4, kv="kivi", kvb=4, state="fp32"),
    "a2k3": dict(w=4, kv="kivi", kvb=3, state="s8ef"),
    "a2mix": dict(w=4, kv="kivi", kvb="mix", state="s8ef"),
    "a6": dict(w=3, kv="kivi", kvb=4, state="s8ef"),
}
DESC = {
    "a0": "BF16 W, BF16 KV, FP32 state",
    "a1": "BF16 W, HybridQuant KV4 g128 + S8EF (E-0054 port)",
    "a2": "AWQ+GPTQ W4 g128, KIVI KV4, S8EF",
    "a3": "W4, KIVI KV2, S8EF",
    "a4": "W4, KIVI KV4, PACE-4/8",
    "a5": "W4, KIVI KV4, FP32 state",
    "a2k3": "W4, KIVI KV3, S8EF",
    "a2mix": "W4, KIVI KV2 on all attention layers except 27 and 31 (KV4), S8EF",
    "a6": "AWQ+GPTQ W3 g128, KIVI KV4, S8EF",
}


def wkey(arm):
    w = ARMS[arm]["w"]
    return "bf16" if w >= 16 else f"awqgptq{w}"


def hq_config(state=True):
    from hybridquant.hooks import HybridQuantConfig
    return HybridQuantConfig.uniform(4, 8 if state else 16, kv_group=128, state_group=128,
                                     state_error_feedback=state)


def cap_memory():
    import os
    g = float(os.environ.get("E84_MEM_GIB", "0") or 0)
    if g > 0:
        torch.cuda.set_per_process_memory_fraction(min(1.0, g * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory))
    return g


def load_model(path):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda",
                                                 attn_implementation="sdpa").eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


def set_weights(model, key, keep_fp=False):
    """Swap the decoder linears to weight set `key` (bf16 | awqgptq4 | awqgptq3). Returns (WeightSets, info)."""
    from e61 import WeightSets
    ws = WeightSets(model, [] if key == "bf16" else [key])
    info = {"key": key, "n_linears": len(ws.mods)}
    if key != "bf16":
        ws.set(key)
        info.update(sha16_first16MiB=ws.sha.get(key), relerr_frob=ws.relerr(key))
        if not keep_fp:
            ws.fp, ws.sets = {}, {key: ws.sets[key]}
            torch.cuda.empty_cache()
    return ws, info


def calibrate_pace(model, tok):
    """E-0064 run_eval.py: PACE-4/8 + int8 k/v buffer calibrated on wikitext-2 test, 8 x 2048 tokens."""
    import arms as A
    from datasets import load_dataset
    wt = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")["text"]
    calib = tok("".join(wt), return_tensors="pt").input_ids[0][: 8 * 2048].view(8, 2048)
    pace, rep = A.pace48_int8buf(model, calib)
    info = {"pace_report": {k: (v if isinstance(v, (int, float, str)) else str(v)) for k, v in rep.items()},
            "pace_hi_heads": {int(k): torch.nonzero(m).view(-1).tolist() for k, m in pace.masks.items()}}
    return pace, info


class SessProc:
    """E-0061 gsm61 / E-0066 SessProc: the cache session after every forward call (pad positions masked for KIVI K)."""

    def __init__(self, sess, cache, pmask):
        self.sess, self.cache, self.pmask, self.n = sess, cache, pmask, 0

    def __call__(self, input_ids, scores):
        n_cache = self.cache.layers[self.sess.att[0]].keys.shape[-2]
        B = self.pmask.shape[0]
        valid = torch.cat([self.pmask, torch.ones(B, n_cache - self.pmask.shape[1], dtype=torch.bool,
                                                  device=self.pmask.device)], 1)
        self.sess.after_forward(self.cache, valid, record=(self.n == 0))
        self.n += 1
        return scores


class ArmRuntime:
    def __init__(self, model, arm, pace=None):
        self.model, self.arm, self.c, self.pace = model, arm, ARMS[arm], pace
        assert (self.c["state"] == "pace48") == (pace is not None)
        self.last_stats = None

    def session(self):
        """e61.Sess61 for the KIVI arms (S8EF inside it when the state rule is s8ef), a no-op session otherwise."""
        from e61 import Sess61
        c = self.c
        kv = c["kvb"] if c["kv"] == "kivi" else 16
        if kv == "mix":  # per attention layer bits (E-0079 split A: layers 27, 31 at KV4, the rest KV2)
            kv = {i: (4 if i in (27, 31) else 2) for i in range(10**3)}
        st = "s8ef" if c["state"] == "s8ef" else "fp"
        return Sess61(self.model, dict(w=c["w"], wq=None, kv=kv, state=st))

    def make_cache(self):
        if self.c["kv"] == "hq":
            from hybridquant.hooks import make_cache
            return make_cache(self.model)
        import arms as A
        return A.make_cache(self.model)

    def context(self, state=True):
        """Store-time hooks of the arm (HybridQuant hooks for a1, statequant.apply for a4), else a null context."""
        if self.c["kv"] == "hq":
            from hybridquant.hooks import QuantStats, quantized_cache
            self.last_stats = QuantStats()
            return quantized_cache(hq_config(state), self.last_stats, track_error=True)
        if self.c["state"] == "pace48":
            import statequant as sq
            return sq.apply(self.model, self.pace)
        return contextlib.nullcontext()

    def begin(self, pmask):
        """GSM8K (model.generate): -> cache, [processors], context, session."""
        cache = self.make_cache()
        sess = self.session()
        procs = [SessProc(sess, cache, pmask)] if self.c["kv"] == "kivi" or self.c["state"] == "s8ef" else []
        return cache, procs, self.context(), sess
