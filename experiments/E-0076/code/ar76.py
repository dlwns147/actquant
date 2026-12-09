"""E-0076 AutoRound (package auto-round, SignRound) on Qwen3.5-4B: asym int, g<group>, 200 iterations, 128 sequences x 2048
tokens of E-0061's AWQ calibration text (same get_awq_calib_dataset blocks as awqclip76.py). GDN gates in_proj_a /
in_proj_b, lm_head, norms, embedding stay BF16. Other AutoRound settings: package defaults (batch 8, lr 1/iters, min-max
tuning on, quantized inputs to the next block). The GDN chunk kernel runs outside autocast (fp32, as at inference).
Output: dequantized BF16 weights, same keys as E-0068's qweights."""
import argparse, json, os, sys, time
os.environ.setdefault("USE_HUB_KERNELS", "NO")
import torch
sys.path.insert(0, "/SSD/actquant_rloop/work/search_tf5")
from quant.base import get_awq_calib_dataset
import transformers.models.qwen3_5.modeling_qwen3_5 as MQ
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--bits", type=int, required=True)
ap.add_argument("--group", type=int, default=128)
ap.add_argument("--iters", type=int, default=200)
ap.add_argument("--nsamples", type=int, default=128)
ap.add_argument("--seqlen", type=int, default=2048)
ap.add_argument("--model", required=True)
ap.add_argument("--outdir", required=True)
ap.add_argument("--meta", required=True)
a = ap.parse_args()
t0 = time.time()
_orig = MQ.torch_chunk_gated_delta_rule
def _fp32_kernel(*x, **k):
    with torch.autocast("cuda", enabled=False):
        return _orig(*x, **k)
MQ.torch_chunk_gated_delta_rule = _fp32_kernel

# auto-round hands every block the raw all-ones 2-D mask; these blocks need None (no padding: sdpa then runs is_causal)
MASKED = [0]
_fw = MQ.Qwen3_5DecoderLayer.forward
def _nomask(self, hidden_states, *x, **k):
    m = k.pop("attention_mask", None)
    if m is not None and m.dim() == 2 and not bool((m != 0).all()):
        # auto-round zeros trailing repeats of the last token (its loss mask); causal, so earlier positions are unaffected
        z = (m != 0).long()
        assert bool((z[:, 1:] <= z[:, :-1]).all()), ("non-suffix zeros", (z == 0).sum(-1).tolist())
        MASKED[0] = max(MASKED[0], int((z == 0).sum(-1).max()))
    return _fw(self, hidden_states, *x, attention_mask=None, **k)
MQ.Qwen3_5DecoderLayer.forward = _nomask

tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="sdpa")
model.config.use_cache = False
KEEP = ("linear_attn.in_proj_a", "linear_attn.in_proj_b")
lin = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and ".layers." in n]
gates = [n for n in lin if n.endswith(KEEP)]
quant = [n for n in lin if n not in gates]
assert len(quant) == 200 and len(gates) == 48, (len(quant), len(gates))
blocks = get_awq_calib_dataset("pileval", tokenizer=tok, n_samples=4000, block_size=a.seqlen)
calib = torch.cat(blocks[:a.nsamples], 0)
assert tuple(calib.shape) == (a.nsamples, a.seqlen)
W0 = {n: model.get_submodule(n).weight.detach().cpu().clone() for n in lin}
from torch.utils.data import DataLoader
import auto_round
from auto_round import AutoRound
import auto_round.utils.model as ARM
# the text-only model is loaded, but the checkpoint folder also holds a vision config: make auto-round take its LLM path
ARM.is_mllm_model = lambda *x, **k: False
import auto_round.context.model as ARC
ARC.is_mllm_model = ARM.is_mllm_model
ar = AutoRound(model, tokenizer=tok, scheme="W4A16", bits=a.bits, group_size=a.group, sym=False, iters=a.iters,
               nsamples=a.nsamples, seqlen=a.seqlen, batch_size=8, dataset=DataLoader(calib, batch_size=8, shuffle=False),
               layer_config={n: {"bits": 16} for n in gates}, device_map=0, enable_torch_compile=False, seed=42)
qm, cfg = ar.quantize()
sec = time.time() - t0
sd, info = {}, {}
mods = dict(qm.named_modules())
for n in quant:
    m = mods[n]
    W = m.weight.detach().float().cpu()
    G = W.reshape(W.shape[0], -1, a.group)[:16]
    nd = int(max(len(torch.unique(G[r, c])) for r in range(0, G.shape[0], 8) for c in range(G.shape[1])))
    info[n] = dict(bits=int(getattr(m, "bits", -1)), sym=bool(getattr(m, "sym", None)), group=int(getattr(m, "group_size", -1)),
                   max_distinct=nd, relerr_frob=float((W - W0[n].float()).norm() / W0[n].float().norm()))
    assert nd <= 2 ** a.bits and info[n]["relerr_frob"] > 0, (n, info[n])
    sd[n] = W.to(torch.bfloat16).contiguous()
for n in gates:
    assert torch.equal(mods[n].weight.detach().cpu().to(torch.bfloat16), W0[n]), n
from safetensors.torch import save_file
os.makedirs(a.outdir, exist_ok=True)
path = f"{a.outdir}/w{a.bits}.safetensors"
save_file(sd, path, metadata={"bits": str(a.bits), "n": str(len(sd))})
os.makedirs(os.path.dirname(a.meta), exist_ok=True)
json.dump(dict(bits=a.bits, group=a.group, iters=a.iters, nsamples=a.nsamples, seqlen=a.seqlen, auto_round=auto_round.__version__,
               torch=torch.__version__, sec_total=round(sec, 1), peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30,
               path=path, n_linears=len(sd), bytes_file=os.path.getsize(path), linears=info), open(a.meta, "w"), indent=1)
print("max suffix-masked positions per sequence", MASKED[0])
print("saved", path, len(sd), f"{sec:.0f}s", flush=True)
