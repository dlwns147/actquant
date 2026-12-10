"""E-0081 sanity (one GPU): E-0068 W4 / W3 (AWQ+GPTQ) and every E-0081 weight set against BF16 on the same inputs.
 - per linear: relative output error tr(D H D^T) / tr(W H W^T), H from the BF16 model's inputs on 32 x 2048 tokens of the
   calibration text (one shared H for all sets, so the sets are comparable), summarised per linear type;
 - relative Frobenius error; distinct values per group where the stored values are the grid itself;
 - model-level health check: mean next-token NLL on 8 x 2048 wikitext-2 test tokens (BF16 W / KV / state path otherwise).
Expected: W4 < W3 for AWQ+GPTQ and, per method, W3 error < W2 error; NLL finite."""
import argparse, json, os, statistics, sys
from collections import defaultdict
import torch
sys.path.insert(0, "/SSD/actquant_rloop/work/search_tf5")
import arms76 as R
from cells76 import sha16
from quant.base import get_awq_calib_dataset
from safetensors import safe_open

ap = argparse.ArgumentParser()
ap.add_argument("--sets", required=True, help="comma list of E-0081 weight sets")
ap.add_argument("--out", required=True)
a = ap.parse_args()
paths = {"w4-awqgptq(E-0068)": ("/SSD/huggingface/actquant_E-0068/qweights/w4.safetensors", 4, 128),
         "w3-awqgptq(E-0068)": ("/SSD/huggingface/actquant_E-0068/qweights/w3.safetensors", 3, 128)}
for s in a.sets.split(","):
    paths[s] = (f"{R.QROOT}/{s}/w{s[1]}.safetensors", int(s[1]), 32 if s.endswith("g32") else 128)
model, tok = R.load_model(os.environ["M4B"])
calib = torch.cat(get_awq_calib_dataset("pileval", tokenizer=tok, n_samples=4000, block_size=2048)[:32], 0)
from datasets import load_dataset
wt = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")["text"]
ev = tok("".join(wt), return_tensors="pt").input_ids[0][:8 * 2048].view(8, 2048)


@torch.no_grad()
def nll():
    t = 0.0
    for x in ev.cuda():
        lg = model(input_ids=x[None], use_cache=False).logits[0, :-1].float()
        t += float(torch.nn.functional.cross_entropy(lg, x[1:]))
    return t / len(ev)


f0 = {k: safe_open(p, "pt", device="cuda") for k, (p, _, _) in paths.items()}
names = sorted(f0["w4-awqgptq(E-0068)"].keys())
mods = {n: model.get_submodule(n) for n in names}
H = {}


def hook(n):
    def f(m, i, o):
        x = i[0].reshape(-1, i[0].shape[-1]).float()
        h = x.t() @ x
        H[n] = H[n].add_(h) if n in H else h
    return f


res = {}
res["bf16"] = {"nll": nll()}
hs = [m.register_forward_hook(hook(n)) for n, m in mods.items()]
with torch.no_grad():
    for j in range(0, 32, 4):
        model.model(input_ids=calib[j:j + 4].cuda(), use_cache=False)
for h in hs:
    h.remove()
W0 = {n: m.weight.data for n, m in mods.items()}
base = {n: float(((W0[n].float() @ H[n]) * W0[n].float()).sum()) for n in names}
for k, (p, b, g) in paths.items():
    assert sorted(f0[k].keys()) == names, k
    by, rec, fn, fd, nd = defaultdict(list), {}, 0.0, 0.0, 0
    for n in names:
        W = f0[k].get_tensor(n)
        D = W.float() - W0[n].float()
        e = float(((D @ H[n]) * D).sum()) / base[n]
        rec[n] = e
        by[n.split(".", 3)[3]].append(e)
        fn += float(D.pow(2).sum()); fd += float(W0[n].float().pow(2).sum())
        if "-ar" in k or n.endswith(("out_proj", "o_proj")):
            q = W[:64].reshape(-1, g)[::7]
            q = q.sort(-1).values
            nd = max(nd, int(((q[:, 1:] != q[:, :-1]).sum(-1) + 1).max()))
        mods[n].weight.data = W
    res[k] = dict(path=p, file_sha16=sha16(p), nll=nll(), relerr_frob=(fn / fd) ** 0.5, rel_out_err_median=statistics.median(rec.values()),
                  rel_out_err_mean=statistics.mean(rec.values()), by_type={t: statistics.mean(v) for t, v in by.items()},
                  by_type_max={t: max(v) for t, v in by.items()}, max_distinct=nd, distinct_ok=nd <= 2 ** b, per_linear=rec)
    print(k, {x: y for x, y in res[k].items() if x not in ("per_linear", "by_type_max")}, flush=True)
    for n in names:
        mods[n].weight.data = W0[n]
print("bf16", res["bf16"])
json.dump(res, open(a.out, "w"), indent=1)
