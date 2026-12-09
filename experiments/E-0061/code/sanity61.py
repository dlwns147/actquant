"""E-0061 unit sanity checks -> <out>/unit.json
 (1) fq_masked with every position valid == fq_asym (bit-exact); with pads, the valid entries equal fq_asym of the
     valid-only tensor (bit-exact) and pads are untouched;
 (2) Sess61 KIVI on a B=1 MK-NIAH prefill == search_tf5 HybridQ.quant_kv with E-0058's config (K=V bits, G=R=32),
     bit-exact on every attention layer, bits 4 / 3 / 2;
 (3) Sess61 S8EF state store == hybridquant's store hook arithmetic (Q(S + r), r = (S + r) - Q(S + r)) over 3 decode
     steps (bit-exact), and the BF16-state / KV16 session leaves logits identical to a plain step;
 (4) weight sets: relative weight error per set (AWQ+GPTQ vs RTN at the same bits) and the file's linear count.
"""
import argparse
import copy
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402

from common59 import HybridQ, fq_asym, load_model, log, make_mk, prefill, wiki_paragraphs  # noqa: E402
from e61 import CELLS, STATE_SPEC, Sess61, WeightSets, fake_quant, fq_masked  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--wsets", default="awqgptq4,awqgptq3,awqgptq2,rtn4,rtn3,rtn2")
a = ap.parse_args()
res = {}
torch.manual_seed(0)
x = torch.randn(2, 2, 96, 256, dtype=torch.bfloat16, device="cuda") * 3
res["masked_allvalid_exact"] = bool(torch.equal(fq_masked(x, 2, 32, -2, torch.ones(2, 1, 96, 1, dtype=torch.bool,
                                                                                    device="cuda")), fq_asym(x, 2, 32, -2)))
valid = torch.ones(2, 1, 96, 1, dtype=torch.bool, device="cuda")
valid[0, :, :40] = False  # row 0: 40 left pads (group 0 all pad, group 1 partly)
xp = x.clone()
xp[0, :, :40] = 1e4  # huge pad values must not change the valid entries' grid
y = fq_masked(xp, 2, 32, -2, valid)
ref_row1 = fq_asym(x[1:], 2, 32, -2)
g1 = x[0:1, :, 32:64].clone()
g1v = g1[:, :, 8:]
mn, mx = g1v.float().amin(-2, keepdim=True), g1v.float().amax(-2, keepdim=True)
sc = ((mx - mn) / 3).clamp_min(1e-10)
g1q = (torch.round((g1v.float() - mn) / sc).clamp(0, 3) * sc + mn).to(x.dtype)
res["masked_pad_exact"] = bool(torch.equal(y[1:], ref_row1) and torch.equal(y[0, :, :40], xp[0, :, :40])
                               and torch.equal(y[0:1, :, 40:64], g1q) and torch.equal(y[0:1, :, 64:],
                                                                                         fq_asym(x[0:1, :, 64:], 2, 32, -2)))
log("masked", res["masked_allvalid_exact"], res["masked_pad_exact"])

model, tok, impl = load_model()
pr = make_mk(tok, wiki_paragraphs("train"), n=1, seed=61999)[0]
cache0, _ = prefill(model, pr["ctx_ids"][:4000])
kv = {}
for b in (4, 3, 2):
    c1, c2 = copy.deepcopy(cache0), copy.deepcopy(cache0)
    s1 = Sess61(model, dict(w=16, wq=None, kv=b, state="bf16"))
    s1.after_forward(c1)
    s2 = HybridQ(model, {"kv": {i: (b, b) for i in s1.att}, "kv_group": 32, "kv_residual": 32})
    s2.quant_kv(c2)
    ok = all(torch.equal(c1.layers[i].keys, c2.layers[i].keys) and torch.equal(c1.layers[i].values, c2.layers[i].values)
             for i in s1.att)
    changed = any(not torch.equal(c1.layers[i].keys, cache0.layers[i].keys) for i in s1.att)
    for t in pr["q_ids"][:3]:
        s1.step(torch.tensor([[t]], device="cuda:0"), c1)
        s2.step(torch.tensor([[t]], device="cuda:0"), c2)
    ok2 = all(torch.equal(c1.layers[i].keys, c2.layers[i].keys) for i in s1.att)
    kv[b] = dict(exact_snapshot=ok, exact_after_3_steps=ok2, changed=changed, n_quant=s1.kv_done)
res["kivi_vs_hybridq"] = kv
log("kivi", kv)
# state EF
c1 = copy.deepcopy(cache0)
s1 = Sess61(model, dict(w=16, wq=None, kv=16, state="s8ef"))
rec = s1.rec
S_prev = {i: cache0.layers[i].recurrent_states[0].clone() for i in rec}
s1.after_forward(c1)
r = {}
ok = True
for i in rec:
    q = fake_quant(S_prev[i], STATE_SPEC)
    r[i] = S_prev[i].float() - q.float()
    ok &= torch.equal(c1.layers[i].recurrent_states[0], q)
c_ref = copy.deepcopy(c1)
for t in pr["q_ids"][:3]:
    ids = torch.tensor([[t]], device="cuda:0")
    model(input_ids=ids, past_key_values=c_ref, use_cache=True, logits_to_keep=1)
    for i in rec:
        S = c_ref.layers[i].recurrent_states[0]
        xx = S.float() + r[i]
        q = fake_quant(xx.to(S.dtype), STATE_SPEC)
        r[i] = xx - q.float()
        S.copy_(q)
    s1.step(ids, c1)
ok_steps = all(torch.equal(c1.layers[i].recurrent_states[0], c_ref.layers[i].recurrent_states[0]) for i in rec)
res["state_ef"] = dict(exact_snapshot=bool(ok), exact_after_3_steps=bool(ok_steps), n_layers=len(rec),
                       relerr_snapshot=float(sum((fake_quant(S_prev[i], STATE_SPEC).float() - S_prev[i].float()).norm()
                                                 / S_prev[i].float().norm() for i in rec) / len(rec)),
                       state_dtype=str(S_prev[rec[0]].dtype))
c1, c2 = copy.deepcopy(cache0), copy.deepcopy(cache0)
s1 = Sess61(model, CELLS["w16_kv16_bf16"])
s1.after_forward(c1)
ids = torch.tensor([[pr["q_ids"][0]]], device="cuda:0")
l1 = s1.step(ids, c1)
l2 = model(input_ids=ids, past_key_values=c2, use_cache=True, logits_to_keep=1).logits[:, -1].float()
res["bf16_session_identity"] = bool(torch.equal(l1, l2))
log("state", res["state_ef"], "identity", res["bf16_session_identity"])
del cache0, c1, c2, c_ref
ws = WeightSets(model, a.wsets.split(","))
res["weight_relerr"] = {k: ws.relerr(k) for k in ws.sets if k != "bf16"}
res["weight_sha"] = ws.sha
log("weights", res["weight_relerr"])
res["pass"] = bool(res["masked_allvalid_exact"] and res["masked_pad_exact"] and all(
    v["exact_snapshot"] and v["exact_after_3_steps"] and v["changed"] for v in kv.values())
    and res["state_ef"]["exact_snapshot"] and res["state_ef"]["exact_after_3_steps"] and res["bf16_session_identity"])
os.makedirs(a.out, exist_ok=True)
json.dump(res, open(os.path.join(a.out, "unit.json"), "w"), indent=1)
log("pass", res["pass"])
