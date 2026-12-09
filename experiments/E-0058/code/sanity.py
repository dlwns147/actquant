"""E-0058 sanity tests (prereg "Sanity test") -> results/smoke/sanity.json.

 1. answer-rule fixtures as in E-0057 (12 text cases + 5 token-level scored_text cases).
 2. count-bootstrap known answer (net 25 / 0 / 9 of 200) and the per-length decision rule on constructed cases.
 3. fp parity with the stock model: the fp arm path (after the weights were swapped to b0 and back) vs the stock
    model called with the same calls before any swap: max |d logits| <= 1e-3 on 4 prompts at 8K.
 4. BF16 restore of ALL rows of every linear on top of b0 equals b0 with W16 (KIVI K2 V4 in both): question logits
    identical (max |d| = 0) on 2 prompts at 8K.
 5. Structural: WeightArms' W4 copy equals hybridq.quantize_weights(model, 4, 128) on every linear; prodW changes only
    rows [0, 2 key_dim) of each GDN in_proj_qkv; attnQK changes only the attention q_proj / k_proj; prodW_aff(8k)
    changes exactly the locked rows; fp key / state errors vs itself are 0.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402

import aggregate  # noqa: E402
from common58 import (HybridQ, WeightArms, answer, arm_specs, capture_keys, classify, ids_sha, key_errors,  # noqa: E402
                      kv_cfg, layer_kinds, log, load_model, make_prompts, prefill, producer_rows, scored_text, stop_ids,
                      wiki_paragraphs)

E = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(E, "results", "smoke", "sanity.json")
res = {}

# 1. fixtures -----------------------------------------------------------------------------------------------------
pr = dict(target=0, recs=[dict(adj="silver", ani="falcon"), dict(adj="golden", ani="tiger"),
                          dict(adj="quiet", ani="otter")])
fx = [(" golden tiger.", "wrong_record"), (" golden tiger. The value of record ABC is quiet otter.", "malformed"),
      (" silver falcon.", "correct"), (" Silver Falcon", "malformed"), (" Golden Tiger.", "malformed"),
      (" silver  falcon", "malformed"), (' "silver falcon".', "correct"),
      (" **silver falcon**", "correct"), (" silver tiger.", "malformed"), (" silver falcon and golden tiger", "malformed"),
      (" the value is silver falcon", "malformed"), ("", "malformed")]
got = [(t, want, classify(t, pr)[0], classify(t, pr)[2]) for t, want in fx]
res["fixtures"] = dict(cases=got, pass_=all(g == w for _, w, g, _ in got))
log("fixtures", res["fixtures"]["pass_"])

# 2. bootstrap known answer + decision rule -------------------------------------------------------------------------
d = [0] * 200
for i in range(10, 35):
    d[i] = 1
net, lo, hi, _ = aggregate.boot_counts(d)
n0, l0, h0, _ = aggregate.boot_counts([0] * 200)
n9, l9, h9, _ = aggregate.boot_counts([1] * 9 + [0] * 191)
LD = aggregate.length_decision
cases = dict(
    qualify=LD(25, 16, 34, 20, True)["qualifies"] is True,
    disc19_open=LD(25, 16, 34, 19, True)["status"] == "open",
    disc9_close=LD(25, 16, 34, 9, True)["closes"] is True,
    avail_close=LD(9, 4, 15, 30, True)["closes"] is True,
    saturated_neither=(lambda x: not x["qualifies"] and not x["closes"] and x["AVAIL"])(LD(25, 16, 34, 30, False)),
    verdict_win=aggregate.verdict({"8k": dict(testable=True, decision=LD(25, 16, 34, 20, True)),
                                   "32k": dict(testable=False, decision=LD(25, 16, 34, 30, False))}) == "WIN",
    verdict_kill=aggregate.verdict({"8k": dict(testable=True, decision=LD(25, 16, 34, 5, True)),
                                    "32k": dict(testable=False, decision=LD(0, 0, 0, 0, False))}) == "KILL",
    verdict_infeasible=aggregate.verdict({"8k": dict(testable=False, decision=LD(25, 16, 34, 5, False))}).startswith("INFEASIBLE"))
res["bootstrap_known"] = dict(case_25=dict(net=net, lower=lo, upper=hi), case_0=[n0, l0, h0], case_9=[n9, l9, h9],
                              decision_cases=cases,
                              pass_=(net == 25 and 15 <= lo <= 25 <= hi <= 35 and (n0, l0, h0) == (0, 0, 0)
                                     and n9 == 9 and all(cases.values())))
log("bootstrap", res["bootstrap_known"])

# GPU tests -------------------------------------------------------------------------------------------------------
model, tok, impl = load_model()
dev = "cuda:0"
kinds = layer_kinds(model)
REC = [i for i, k in kinds.items() if k == "recurrent"]
ATT = [i for i, k in kinds.items() if k == "attention"]
stops = stop_ids(tok)
enc = lambda x: tok.encode(x, add_special_tokens=False)  # noqa: E731
IM_END, VS = tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|vision_start|>")
NL = [i for i in enc(".\n") if i in stops][:1]
tfx = [("gold + <|im_end|>", enc(" silver falcon") + [IM_END], "correct"),
       ("gold + newline token", enc(" silver falcon") + NL, "correct"),
       ("distractor + <|im_end|>", enc(" golden tiger.") + [IM_END], "wrong_record"),
       ("non-stop special token inside the answer", enc(" silver") + [VS] + enc(" falcon") + [IM_END], "malformed"),
       ("non-stop special token inside a distractor", enc(" golden") + [VS] + enc(" tiger"), "malformed")]
tgot = [(name, ids, scored_text(tok, ids), want, classify(scored_text(tok, ids), pr)[0]) for name, ids, want in tfx]
res["fixtures_scored_text"] = dict(cases=tgot, pass_=all(g == w for *_, w, g in tgot) and len(NL) == 1 and VS not in stops)
log("scored_text fixtures", res["fixtures_scored_text"]["pass_"])

man = {json.loads(x)["pid"]: json.loads(x) for x in open(os.path.join(E, "results", "manifest.jsonl"))}
P8 = [p for p in make_prompts(tok, wiki_paragraphs("train")) if p["L"] == 8192][:4]
for p in P8:
    assert ids_sha(p) == man[p["pid"]]["ids_sha"]


@torch.no_grad()
def q_logits(pr, kv):
    c, _ = prefill(model, pr["ctx_ids"])
    s = HybridQ(model, kv)
    s.snapshot(c, record=False)
    box, cb = capture_keys(ATT, REC)
    sig, gen, stopped, ql = answer(model, s, c, pr, stops, gen_cap=0, after_q=cb)
    del c
    return ql[0], box


@torch.no_grad()
def stock(pr):  # the stock model with the same calls, no HybridQ
    cache, out = None, None
    for a in range(0, len(pr["ctx_ids"]), 1024):
        out = model(input_ids=torch.tensor([pr["ctx_ids"][a:a + 1024]], device=dev), past_key_values=cache,
                    use_cache=True, logits_to_keep=1)
        cache = out.past_key_values
    for t in pr["q_ids"]:
        out = model(input_ids=torch.tensor([[t]], device=dev), past_key_values=cache, use_cache=True, logits_to_keep=1)
    return out.logits[0, -1].float()


ref = [stock(p) for p in P8]  # before any weight swap
wa = WeightArms(model)
exch = json.load(open(os.path.join(E, "results", "exchange.json")))
SPEC = arm_specs(model, exch, 8192)

# 5. structural
prod = producer_rows(model)
from model.hybrid.hybridq import quantize_weights  # noqa: E402

wa.set("fp", {"w4": False})
nq = quantize_weights(model, 4, 128)  # in place on the model's (fp) weights -> new tensors; wa.fp keeps the originals
same_q = all(torch.equal(m.weight.data, wa.q[n]) for n, m in wa.mods.items())
wa.set("fp", {"w4": False})
diff_rows = {}
for an in ("prodW", "attnQK", "prodW_aff", "b0"):
    sp = SPEC[an]
    wa.set(sp["wkey"], sp["w"])
    ch = {}
    for n, m in wa.mods.items():
        r = (m.weight.data != wa.q[n]).any(1).nonzero().flatten().tolist()
        if r:
            ch[n] = r
    diff_rows[an] = ch
exp_aff = {}
for n, r in exch["prodW_aff_rows"]["8k"]:
    exp_aff.setdefault(n, set()).add(r)
# rows whose W4 copy equals BF16 by chance would not show up as changed; count them
aff_ok = all(set(v) <= exp_aff.get(n, set()) for n, v in diff_rows["prodW_aff"].items())
aff_eq = {n: sorted(exp_aff[n] - set(diff_rows["prodW_aff"].get(n, []))) for n in exp_aff}
prodW_ok = (set(diff_rows["prodW"]) == set(prod)
            and all(set(v) <= set(range(prod[n])) for n, v in diff_rows["prodW"].items()))
att_names = {f"{i}.self_attn.{p}" for i in ATT for p in ("q_proj", "k_proj")}
attn_ok = set(diff_rows["attnQK"]) == att_names
res["structure"] = dict(n_linears=len(wa.mods), quantize_weights_count=nq, w4_equals_hybridq_quantize_weights=same_q,
                        b0_changed_rows=sum(len(v) for v in diff_rows["b0"].values()),
                        prodW_changed_rows=sum(len(v) for v in diff_rows["prodW"].values()),
                        prodW_inventory=sum(prod.values()), prodW_only_producer_rows=prodW_ok,
                        attnQK_changed_modules=sorted(diff_rows["attnQK"]), attnQK_ok=attn_ok,
                        prodW_aff8k_changed_rows=sum(len(v) for v in diff_rows["prodW_aff"].values()),
                        prodW_aff8k_locked_rows=sum(len(v) for v in exp_aff.values()),
                        prodW_aff8k_rows_equal_in_w4=sum(len(v) for v in aff_eq.values()), prodW_aff_subset_ok=aff_ok,
                        pass_=same_q and prodW_ok and attn_ok and aff_ok and not diff_rows["b0"])
log("structure", res["structure"])

# 3. fp parity after swapping b0 -> fp
wa.set("w4", {"w4": True})
wa.set("fp", {"w4": False})
par = []
for p, r in zip(P8, ref):
    ql, box = q_logits(p, {})
    kq, ks, sd = key_errors(box, box)
    par.append(dict(pid=p["pid"], maxabs_fp_vs_stock=float((ql - r).abs().max()),
                    self_key_err=max(list(kq.values()) + list(ks.values()) + list(sd.values()))))
res["fp_parity"] = dict(rows=par, pass_=all(x["maxabs_fp_vs_stock"] <= 1e-3 and x["self_key_err"] == 0 for x in par))
log("fp parity", res["fp_parity"])

# 4. all-row restore on b0 == W16 with the same KIVI
allrows = {n: torch.arange(W.shape[0], device=dev) for n, W in wa.fp.items()}
kv2 = kv_cfg(ATT, 2)
rr = []
for p in P8[:2]:
    wa.set("allrows", {"w4": True, "rows": allrows})
    la, _ = q_logits(p, kv2)
    wa.set("fp", {"w4": False})
    lb, _ = q_logits(p, kv2)
    wa.set("w4", {"w4": True})
    lc, _ = q_logits(p, kv2)
    rr.append(dict(pid=p["pid"], maxabs_allrows_vs_w16=float((la - lb).abs().max()),
                   maxabs_b0_vs_w16=float((lc - lb).abs().max()), identical=bool(torch.equal(la, lb))))
wa.cache.pop("allrows", None)
wa.set("fp", {"w4": False})
res["allrows_restore"] = dict(rows=rr, pass_=all(x["identical"] for x in rr))
log("all-row restore", rr)
res["all_pass"] = all(v["pass_"] for v in res.values() if isinstance(v, dict) and "pass_" in v)
json.dump(res, open(OUT, "w"), indent=1)
log("sanity all_pass", res["all_pass"])
