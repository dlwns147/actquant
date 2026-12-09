"""E-0069 sanity: (1) rtn() == E-0064 arms.quant/deq bit for bit (4 / 6 bit), |x - rtn(x)| <= scale/2;
(2) cache structure of Qwen3.5-2B: GDN layers / attention layers as the config says, FP32 recurrent states,
KV length after a short prefill. Writes the result as JSON to argv[1]."""
import json
import sys

import torch

sys.path.insert(0, "/SSD/actquant_rloop/work/rloop/experiments/E-0064/code")
import arms as e64  # noqa: E402  (read-only import of E-0064's grid)
import run69  # noqa: E402

res = {}
torch.manual_seed(0)
for bits in (4, 6):
    x = torch.randn(2, 16, 128, 128) * torch.rand(2, 16, 128, 1) * 3
    q, s, z = e64.quant(x.reshape(-1, 128), bits)
    ref = e64.deq(q, s, z).view_as(x)
    out = run69.rtn(x, bits)
    err = (x - out).abs().reshape(-1, 128)
    res[f"rtn{bits}_equal_e64"] = bool(torch.equal(ref, out))
    res[f"rtn{bits}_max_err_over_halfstep"] = float((err / (s / 2)).max())
    res[f"rtn{bits}_rel_rmse"] = float((x - out).pow(2).mean().sqrt() / x.pow(2).mean().sqrt())
model = run69.load(run69.os.environ["M2B"])
ids = torch.load(sys.argv[2])["ids"][-2:, :64].cuda()
with torch.no_grad():
    c = model(input_ids=ids, use_cache=True, logits_to_keep=1).past_key_values
res["attn_layers"] = run69.attn_layers(c)
res["gdn_layers"] = sorted(run69.gdn_modules(model))
res["state_dtype_shape"] = [str(c.layers[0].recurrent_states[0].dtype), list(c.layers[0].recurrent_states[0].shape)]
res["kv_shape_l3"] = list(c.layers[3].keys.shape)
res["layer_classes"] = sorted({type(l).__name__ for l in c.layers})
print(json.dumps(res, indent=1))
json.dump(res, open(sys.argv[1], "w"), indent=1)
