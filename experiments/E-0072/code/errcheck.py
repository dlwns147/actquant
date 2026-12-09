"""E-0072 smoke diagnostic: relative state error of each 6-bit arm on real prompt-end states (fp model, 2 dev prompts),
per layer: ||Q(S) - S|| / ||S||, the fraction of values whose code equals the zero code (value rounded to 0), and the
per-head anchored scale over the per-group dynamic scale. usage: errcheck.py --model M --anchor anchor.pt --out x.json"""
import argparse, json
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import arms72 as A
import items as I

p = argparse.ArgumentParser()
p.add_argument("--model", required=True); p.add_argument("--anchor", required=True); p.add_argument("--out", required=True)
a = p.parse_args()
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa").eval()
ids = json.load(open("/SSD/actquant_rloop/work/rloop/experiments/E-0067/results/dev_ids.json"))["ids"][:2]
probs = I.load("train", ids)
tok.padding_side = "left"
txt = [tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True,
                               enable_thinking=True) for _, q, _ in probs]
enc = tok(txt, return_tensors="pt", padding=True).to("cuda")
st = {}


class Cap:
    def store(self, S, layer, is_prefill):
        st[layer] = S.clone(); return S


with torch.no_grad(), A.patched(Cap()):
    model(**enc, past_key_values=A.make_cache(model), use_cache=True)
anc = torch.load(a.anchor)
res = {}
for name in ("rtn6", "weyl6", "rtn6a", "weyl6a"):
    arm = A.Arm72(name, anchor=anc if name.endswith("a") else None)
    per = {}
    for l, S in st.items():
        y = arm.store(S, l, True).float(); x = S.float()
        per[l] = float((y - x).norm() / x.norm())
    res[name] = {"rel_err_median_layer": float(np.median(list(per.values()))), "by_layer": per}
zf = {}
for l, S in st.items():
    sc, zr = anc["scale"][l].cuda().view(1, -1, 1, 1), anc["zero"][l].cuda().view(1, -1, 1, 1)
    zf[l] = float((torch.round(S.float() / sc) == 0).float().mean())
res["anchored_frac_values_to_zero_code"] = zf
res["state_abs_q"] = {l: torch.quantile(S.float().abs().flatten()[::97], torch.tensor([.5, .99], device="cuda")).tolist() for l, S in st.items()}
res["anchor_scale_median_by_layer"] = {l: float(v.median()) for l, v in anc["scale"].items()}
json.dump(res, open(a.out, "w"), indent=1)
print(json.dumps({k: v["rel_err_median_layer"] for k, v in res.items() if isinstance(v, dict) and "rel_err_median_layer" in v}))
print("frac->0 median", np.median(list(zf.values())))
