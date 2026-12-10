"""E-0064 per-item seeded sampler (exec_2 fix 4), shared by run_eval.py and test_sampler.py.

Distribution: exactly the reference decoder E-0063 run_dev.py ran, i.e. HF generate(do_sample=True, temperature=1.0,
top_p=0.95, top_k=20, min_p=0.0) -> the HF warpers in generate()'s own order and classes (transformers
generation/utils.py _get_logits_processor): temperature 1.0 is skipped by HF (== 1.0), TopKLogitsWarper(20) (keeps every
token whose logit >= the 20th largest, so ties at the 20th logit are kept), TopPLogitsWarper(0.95) (ascending sort,
removes cumulative mass <= 0.05, keeps >= 1), MinPLogitsWarper(0.0) (no-op), then softmax in float32 as generate does.
The warpers are called, not re-implemented.

Draw: one float64 uniform per decode step from the item's own CPU torch.Generator seeded SEED_BASE + item id
(consumption is one draw per step whatever the logits, so an item's stream never depends on its batch, arm or ties).
The token is the inverse CDF of the processed distribution in token-id order: the first id whose float64 cumulative
probability exceeds u * total. This samples the processed distribution exactly; only HF's multinomial random stream is
not reproduced (per-item seeds replace E-0063's batch seed, prereg rev 4).
"""
import torch
from transformers import LogitsProcessor, LogitsProcessorList, TopKLogitsWarper, TopPLogitsWarper, MinPLogitsWarper, \
    TemperatureLogitsWarper

SEED_BASE = 64000
TEMP, TOPK, TOPP, MINP = 1.0, 20, 0.95, 0.0


def reference_warpers():
    """The warper list HF generate builds for the reference call (same conditions as _get_logits_processor)."""
    w = []
    if TEMP != 1.0:
        w.append(TemperatureLogitsWarper(TEMP))
    w.append(TopKLogitsWarper(top_k=TOPK, min_tokens_to_keep=1))
    w.append(TopPLogitsWarper(top_p=TOPP, min_tokens_to_keep=1))
    w.append(MinPLogitsWarper(min_p=MINP, min_tokens_to_keep=1))
    return LogitsProcessorList(w)


def processed_probs(input_ids, scores):
    """float32 probabilities of the reference decoder (the tensor HF passes to torch.multinomial)."""
    return torch.softmax(reference_warpers()(input_ids, scores.float()), dim=-1)


def inverse_cdf(probs, u):
    """probs [B, V] (float32), u [B] float64 in [0, 1) -> token ids [B]: first id with cumsum > u * total."""
    cs = probs.double().cumsum(-1)
    v = (u.to(cs.device) * cs[:, -1]).unsqueeze(1)
    j = torch.searchsorted(cs, v, right=True).squeeze(1)
    return j.clamp_max(probs.shape[1] - 1)


class SeededSampler(LogitsProcessor):
    """Records per-step signals and forces the per-item seeded draw through generate()'s greedy step."""

    def __init__(self, item_ids):
        self.gens = [torch.Generator().manual_seed(SEED_BASE + i) for i in item_ids]
        self.warp = reference_warpers()
        self.ent, self.ent_kept, self.top1, self.marg, self.p_tok, self.n_kept = [], [], [], [], [], []

    def __call__(self, input_ids, scores):
        s = scores.float()
        lp_full = torch.log_softmax(s / TEMP, -1)
        self.ent.append((-(lp_full.exp() * lp_full).sum(-1)).cpu())
        tv = torch.topk(s, 2, -1).values
        self.marg.append((tv[:, 0] - tv[:, 1]).cpu())                    # raw-logit top1 - top2 margin
        pr = torch.softmax(self.warp(input_ids, s), dim=-1)              # reference distribution
        kept = pr > 0
        self.n_kept.append(kept.sum(-1).cpu())
        self.ent_kept.append((-(torch.where(kept, pr * torch.log(pr.clamp_min(1e-45)), torch.zeros_like(pr))).sum(-1)).cpu())
        self.top1.append(pr.max(-1).values.cpu())
        u = torch.cat([torch.rand(1, generator=g, dtype=torch.float64) for g in self.gens])
        j = inverse_cdf(pr, u)
        self.p_tok.append(pr.gather(1, j[:, None])[:, 0].cpu())
        out = torch.full_like(scores, -float("inf"))
        out.scatter_(1, j[:, None], 0.0)
        return out
