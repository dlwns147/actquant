"""E-0070 sanity (CPU): (1) run70.rtn == E-0064 arms.quant/deq bit for bit at 4 bit; (2) the layer-0 W3 linears from
code/awqgptq61.py --layers 1 on 4B equal layer 0 of E-0068's full-model W3 run (sequential GPTQ: layer 0 sees the same
inputs), and their relative weight error per linear for 2B / 4B; (3) the AWQ+GPTQ meta of the layer-0 calibration.
usage: python code/sanity.py <out json>"""
import json
import sys

import torch
from safetensors.torch import load_file

sys.path.insert(0, "/SSD/actquant_rloop/work/rloop/experiments/E-0064/code")
import arms as e64  # noqa: E402
import run70  # noqa: E402

res = {}
torch.manual_seed(0)
x = torch.randn(2, 32, 128, 128) * torch.rand(2, 32, 128, 1) * 3
q, s, z = e64.quant(x.reshape(-1, 128), 4)
res["rtn4_equal_e64"] = bool(torch.equal(e64.deq(q, s, z).view_as(x), run70.rtn(x, 4)))
mine = load_file("results/qweights/4b/w3_L1.safetensors")
ref = load_file("/SSD/huggingface/actquant_E-0068/qweights/w3.safetensors")
cmp = {}
for k, v in mine.items():
    cmp[k] = dict(in_e68=k in ref, equal=bool(k in ref and torch.equal(ref[k], v)),
                  max_abs_diff=float((ref[k].float() - v.float()).abs().max()) if k in ref else None)
res["w3_4b_layer0_vs_E0068"] = cmp
for m in ("2b", "4b"):
    meta = json.load(open(f"results/qweights/{m}/w3_meta.json"))
    L0 = meta["layers"]["0"]
    res[f"w3_{m}_layer0"] = dict(block_rel_mse=L0["block_rel_mse"],
                                 linears={n: dict(rel_out_err=r["rel_out_err"], rel_out_err_rtn=r["rel_out_err_rtn"])
                                          for n, r in L0["linears"].items() if n.startswith("linear_attn")})
print(json.dumps(res, indent=1))
json.dump(res, open(sys.argv[1], "w"), indent=1)
