"""exec_2 fix 4: the E-0064 sampler vs the reference sampler on fixed logit vectors with ties.
Reference = the processor list HF generate itself builds (GenerationMixin._get_logits_processor) for E-0063 run_dev.py's
call (do_sample=True, temperature=1.0, top_p=0.95, top_k=20, min_p=0.0), then softmax (what generate passes to
torch.multinomial). Checks:
  A  processed distribution identical (kept set and float32 probabilities, max |diff| == 0) on vectors with ties at the
     20th logit that survive top-p, ties that top-p cuts, and a vocab-size random vector with a forced tie;
  B  the exec_1 sampler (torch.topk keeps exactly 20) differs on the tie vector (documents the fixed bug);
  C  the inverse-CDF draw samples the reference distribution: 400,000 draws, max |freq - p| within 5 sigma, and
     chi-square vs torch.multinomial frequencies on the same distribution;
  D  per-item seeds: an item's draws are the same alone and inside a batch, in any batch order.
Writes results/smoke/sampler_test.json."""
import json, math, types
import torch
from transformers import GenerationConfig, LogitsProcessorList
from transformers.generation.utils import GenerationMixin
import sampler as P

V = 2048


class _D(GenerationMixin):
    def __init__(self):
        self.config = types.SimpleNamespace(is_encoder_decoder=False)
        self.device = torch.device("cpu")


def hf_reference_probs(scores):
    gc = GenerationConfig(do_sample=True, temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, pad_token_id=248044,
                          eos_token_id=248046)
    gc._eos_token_tensor = torch.tensor([248046]); gc._pad_token_tensor = torch.tensor(248044)
    pl = _D()._get_logits_processor(generation_config=gc, input_ids_seq_length=4, encoder_input_ids=torch.zeros(1, 4, dtype=torch.long),
                                    prefix_allowed_tokens_fn=None, logits_processor=LogitsProcessorList(), device="cpu")
    names = [type(p).__name__ for p in pl]
    return torch.softmax(pl(torch.zeros(scores.shape[0], 4, dtype=torch.long), scores.float()), -1), names


def exec1_probs(s):  # the exec_1 sampler's distribution (torch.topk exactly 20, own top-p)
    tv, ti = torch.topk(s, 20, -1)
    pk = torch.softmax(tv, -1)
    keep = (pk.cumsum(-1) - pk) < 0.95
    keep[:, 0] = True
    pk = torch.where(keep, pk, torch.zeros_like(pk)); pk = pk / pk.sum(-1, keepdim=True)
    out = torch.zeros_like(s); out.scatter_(1, ti, pk)
    return out


def vec(kind):
    g = torch.Generator().manual_seed(7)
    s = torch.full((V,), -20.0)
    if kind == "tie20_survives_topp":   # 19 distinct, then 4 tokens tied at the 20th logit; flat enough that they survive top-p
        s[torch.arange(19) * 50] = torch.linspace(3.0, 1.2, 19)
        s[torch.tensor([3, 777, 1500, 2000])] = 1.1
    elif kind == "tie20_cut_by_topp":   # steep head: top-p cuts before the tied tokens
        s[torch.arange(19) * 50] = torch.linspace(12.0, 1.2, 19)
        s[torch.tensor([3, 777, 1500])] = 1.1
    elif kind == "random_with_tie":     # random logits, the 20th..22nd largest forced equal
        s = torch.randn(V, generator=g) * 2.0
        o = torch.argsort(s, descending=True)
        s[o[19:22]] = s[o[19]].clone()
    return s[None]


res = {"A": {}, "B": {}, "C": {}, "D": {}}
ok = True
for kind in ("tie20_survives_topp", "tie20_cut_by_topp", "random_with_tie"):
    s = vec(kind)
    ref, names = hf_reference_probs(s)
    mine = P.processed_probs(torch.zeros(1, 4, dtype=torch.long), s)
    old = exec1_probs(s.float())
    same_set = bool(torch.equal(ref > 0, mine > 0))
    dmax = float((ref - mine).abs().max())
    res["A"][kind] = {"hf_processors": names, "n_kept_ref": int((ref > 0).sum()), "n_kept_mine": int((mine > 0).sum()),
                      "same_kept_set": same_set, "max_abs_prob_diff": dmax}
    ok &= same_set and dmax == 0.0
    res["B"][kind] = {"n_kept_exec1": int((old > 0).sum()), "max_abs_prob_diff_exec1_vs_ref": float((ref - old).abs().max())}
ok &= res["B"]["tie20_survives_topp"]["max_abs_prob_diff_exec1_vs_ref"] > 1e-3     # the old sampler really differed

s = vec("tie20_survives_topp"); ref, _ = hf_reference_probs(s); p = ref[0].double()
N = 400_000
u = torch.rand(N, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
j = P.inverse_cdf(ref.expand(N, -1).contiguous(), u)
freq = torch.bincount(j, minlength=V).double() / N
mult = torch.multinomial(ref[0], N, replacement=True, generator=torch.Generator().manual_seed(2))
fm = torch.bincount(mult, minlength=V).double() / N
sig = torch.sqrt(p * (1 - p) / N).clamp_min(1e-12)
z = float(((freq - p).abs() / sig)[p > 0].max())
kept = p > 0
chi = float((((freq - fm) ** 2) / (p + 1e-30))[kept].sum() * N / 2)    # two-sample chi-square, df = kept - 1
dfree = int(kept.sum()) - 1
res["C"] = {"draws": N, "max_z_inverse_cdf_vs_p": z, "zero_prob_tokens_drawn": int(freq[~kept].sum() * N),
            "chi2_inverse_cdf_vs_multinomial": chi, "df": dfree, "chi2_crit_0.999": dfree + 3.09 * math.sqrt(2 * dfree) + 5}
ok &= z < 5 and res["C"]["zero_prob_tokens_drawn"] == 0 and chi < res["C"]["chi2_crit_0.999"]

ids = [51, 156, 7]
s3 = torch.randn(3, V, generator=torch.Generator().manual_seed(3))
draws = {}
for order in ([51, 156, 7], [7, 51, 156], [156]):
    smp = P.SeededSampler(order)
    rows = [ids.index(i) for i in order]
    seq = []
    for _ in range(5):
        out = smp(torch.zeros(len(order), 4, dtype=torch.long), s3[rows])
        seq.append(out.argmax(-1).tolist())
    for k, i in enumerate(order):
        draws.setdefault(i, []).append([x[k] for x in seq])
same = all(all(d == v[0] for d in v) for v in draws.values())
res["D"] = {"item_draws_identical_across_batches": same, "draws": {str(k): v[0] for k, v in draws.items()}}
ok &= same
res["pass"] = bool(ok)
json.dump(res, open("/SSD/actquant_rloop/work/rloop/experiments/E-0064/results/smoke/sampler_test.json", "w"), indent=1)
print(json.dumps(res, indent=1))
print("ALL_PASS" if ok else "SOME_FAIL")
