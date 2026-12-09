"""E-0059 step 3a: empirical Fisher of the answer-token log-likelihood, per output row of every decoder linear.

Development prompts (separate seeds, results/dev_seeds.json): --n MK-NIAH 16K (seed 59201) + --n lookup 8K (seed 59002).
Input = context + question + gold answer tokens (MK-NIAH: the 7 digit tokens; lookup: '<adj> <animal>', 2 tokens);
loss = -sum log p(gold answer tokens) at the weights of --base (the arms' base model, RTN g128; 16 = BF16) (one forward over the whole prompt, gradient checkpointing
per decoder layer). Per prompt and linear: F_row += sum_j (dL/dW_ij)^2 (fp32). Writes <out>/fisher_rows.pt
({name: fp32 [out_features]}) and <out>/fisher_cost.json (seconds, peak memory, per-prompt loss).
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402

from common59 import (LK_DEV_SEED, WeightArms, MK_DEV_SEED, linear_names, load_model, log, make_lk, make_mk,  # noqa: E402
                      wiki_paragraphs)

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=16)
ap.add_argument("--base", type=int, default=3)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
t0 = time.time()
model, tok, impl = load_model()
lin = linear_names(model)
if a.base < 16:
    wa = WeightArms(model, bits=(a.base,))
    wa.set({"base": a.base})
    wa.q, wa.fp = None, None  # keep only the base tensors (now the modules' weights)
for p in model.parameters():
    p.requires_grad_(False)
for _, m in lin:
    m.weight.requires_grad_(True)
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.train()  # checkpointing is active in train mode only; dropout is 0 in this model
paras = wiki_paragraphs("train")
P = make_mk(tok, paras, n=a.n, seed=MK_DEV_SEED) + make_lk(tok, paras, n=a.n, seed=LK_DEV_SEED)
F = {n: torch.zeros(m.weight.shape[0], device="cuda:0", dtype=torch.float32) for n, m in lin}
per = []
torch.cuda.reset_peak_memory_stats()
t_load = time.time() - t0
for k, pr in enumerate(P):
    t1 = time.time()
    ans = (tok.encode(pr["gold"], add_special_tokens=False) if pr["task"] == "mkniah16k"
           else list(pr["gold_ids"]))
    ids = pr["ctx_ids"] + pr["q_ids"] + ans
    x = torch.tensor([ids], device="cuda:0")
    out = model(input_ids=x, use_cache=False, logits_to_keep=len(ans) + 1)
    lg = out.logits[0, :-1].float()
    lp = torch.log_softmax(lg, -1)[torch.arange(len(ans)), torch.tensor(ans, device="cuda:0")]
    loss = -lp.sum()
    loss.backward()
    with torch.no_grad():
        for n, m in lin:
            F[n] += m.weight.grad.float().pow(2).sum(1)
            m.weight.grad = None
    per.append(dict(pid=pr["pid"], task=pr["task"], n_tok=len(ids), nll=float(loss.detach()), sec=round(time.time() - t1, 2)))
    log(k, pr["pid"], len(ids), f"nll {float(loss.detach()):.3f}", f"{time.time() - t1:.1f}s",
        f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f}G")
    del out, lg, lp, loss
torch.save({n: v.cpu() for n, v in F.items()}, os.path.join(a.out, "fisher_rows.pt"))
cost = dict(n_prompts=len(P), sec_total=time.time() - t0, sec_load=t_load,
            sec_per_prompt=sum(r["sec"] for r in per) / len(per), peak_gb=torch.cuda.max_memory_allocated() / 2**30,
            per_prompt=per, weights=f"base{a.base}", seeds=[MK_DEV_SEED, LK_DEV_SEED])
json.dump(cost, open(os.path.join(a.out, "fisher_cost.json"), "w"), indent=1)
log("done", round(cost["sec_total"]), "s", "peak", round(cost["peak_gb"], 1), "GB")
