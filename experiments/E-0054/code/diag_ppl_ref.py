"""E-0054 diagnostic: is the unpatched 32K prompt-path NLL (one torch-fallback chunk call) consistent with the same
model run in 256-token pieces (statequant Identity, no buffer) and in 1 piece through statequant? 1 window, 4B and 2B."""
import json, math, sys
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
import statequant as sq
out = sys.argv[1]
for mp in sys.argv[2:]:
    tok = AutoTokenizer.from_pretrained(mp)
    model = AutoModelForCausalLM.from_pretrained(mp, dtype=torch.bfloat16, device_map="cuda").eval()
    ids = tok("\n".join(load_dataset("wikitext", "wikitext-2-raw-v1", split="test")["text"]), return_tensors="pt").input_ids[0]
    w = ids[8 * 2048:8 * 2048 + 32768]
    @torch.no_grad()
    def nll(L):
        x = w[:L]
        h = model.model(input_ids=x[None].cuda(), use_cache=False).last_hidden_state[0]
        tot = sum(F.cross_entropy(model.lm_head(h[s:min(s + 4096, L - 1)]).float(), x[s + 1:min(s + 4096, L - 1) + 1].cuda(), reduction="sum").item()
                  for s in range(0, L - 1, 4096))
        return tot / (L - 1)
    for L in (4096, 32768):
        rows = {"none": nll(L)}
        for name, sch in [("identity_p256", sq.Schedule(prefill=256, decode=8, buffer_bits=0)),
                          ("identity_p4096", sq.Schedule(prefill=4096, decode=8, buffer_bits=0))]:
            with sq.apply(model, sq.Identity(), sch):
                rows[name] = nll(L)
        r = dict(model=mp, L=L, **{k: dict(nll=v, ppl=math.exp(v)) for k, v in rows.items()})
        print(json.dumps(r), flush=True); open(out, "a").write(json.dumps(r) + "\n")
    del model; torch.cuda.empty_cache()
