"""E-0057 sanity tests (prereg "Sanity test") -> results/smoke/sanity.json.

 1. answer-rule fixtures (locked rule): exact distractor -> wrong_record; same value + second record -> malformed;
    gold + trailing period -> correct (+ extra cases; case and internal whitespace are kept: capitalized gold or
    distractor -> malformed). 1b (after the tokenizer loads): scored_text drops a terminal EOS, keeps a non-stop
    special token inside the answer (-> malformed).
 2. bootstrap known answer: count bootstrap on constructed paired data.
 3. FP parity: the fp arm (HybridQ with no quant, chunked prefill, question token by token) vs the stock model called
    with the same calls: max |d logits| <= 1e-3 on 4 prompts at 8K. Descriptive: one-shot prefill vs chunked; B=3
    batched FP rows vs B=1 (descriptive only; since exec_2 every arm prefills at B=1).
 4. s3_dec vs the inherited E-0047 implementation (e47_ref.run_arm and its snapshot-and-step call sequence) on 4
    prompts: state and logits equal under matched calls.
 5. 8-bit ingestion writeback on 20 prompts at 8K (B=1, as in production; first 4 prompts also check that the B=1
    ingestion path without rounding reproduces the fp chunked-prefill state exactly) gives the
    fp answer on >= 19/20.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402

import aggregate  # noqa: E402
from common57 import (answer, arm_cfgs, batched_ingest, chunked_prefill, classify, clone_cache, HybridQ, ids_sha,  # noqa: E402
                      layer_kinds, log, load_model, make_prompts, norm_answer, scored_text, state_drift, stop_ids,
                      wiki_paragraphs)

E = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(E, "results", "smoke", "sanity.json")
res = {}

# 1. fixtures ------------------------------------------------------------------------------------------------------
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

# 2. bootstrap known answer -----------------------------------------------------------------------------------------
# 200 prompts: fp wrong on prompts 0-1; arm wrong on 0-1 and 10-34 (25 extra) -> net = 25, rate diff 0.125
d = [0] * 200
for i in range(10, 35):
    d[i] = 1
net, lo, hi, s = aggregate.boot_counts(d)
d0 = [0] * 200  # identical arms -> degenerate interval [0, 0]
n0, l0, h0, _ = aggregate.boot_counts(d0)
d9 = [1] * 9 + [0] * 191
n9, l9, h9, _ = aggregate.boot_counts(d9)
res["bootstrap_known"] = dict(case_25=dict(net=net, lower=lo, upper=hi, decision=aggregate.decide(net, lo, hi),
                                           expect="net 25, interval around 25 (binomial sd ~4.7), WIN"),
                              case_0=dict(net=n0, lower=l0, upper=h0, decision=aggregate.decide(n0, l0, h0)),
                              case_9=dict(net=n9, lower=l9, upper=h9, decision=aggregate.decide(n9, l9, h9)),
                              pass_=(net == 25 and 15 <= lo <= 25 <= hi <= 35 and (n0, l0, h0) == (0, 0, 0)
                                     and aggregate.decide(net, lo, hi) == "WIN"))
log("bootstrap", res["bootstrap_known"])

# GPU tests ----------------------------------------------------------------------------------------------------------
model, tok, impl = load_model()
dev = "cuda:0"
kinds = layer_kinds(model)
REC = [i for i, k in kinds.items() if k == "recurrent"]
ATT = [i for i, k in kinds.items() if k == "attention"]
ARMS = arm_cfgs(REC, ATT)
stops = stop_ids(tok)

# 1b. scored_text fixtures (exec_3): terminal EOS dropped; a non-stop special token inside the answer stays -> malformed
enc = lambda x: tok.encode(x, add_special_tokens=False)  # noqa: E731
IM_END, VS = tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|vision_start|>")
NL = [i for i in enc(".\n") if i in stops][:1]
assert VS not in stops and IM_END in stops
tfx = [("gold + <|im_end|>", enc(" silver falcon") + [IM_END], "correct"),
       ("gold + newline token", enc(" silver falcon") + NL, "correct"),
       ("distractor + <|im_end|>", enc(" golden tiger.") + [IM_END], "wrong_record"),
       ("non-stop special token inside the answer", enc(" silver") + [VS] + enc(" falcon") + [IM_END], "malformed"),
       ("non-stop special token inside a distractor", enc(" golden") + [VS] + enc(" tiger"), "malformed")]
tgot = [(name, ids, scored_text(tok, ids), want, classify(scored_text(tok, ids), pr)[0]) for name, ids, want in tfx]
res["fixtures_scored_text"] = dict(cases=tgot, pass_=all(g == w for *_, w, g in tgot) and len(NL) == 1)
log("scored_text fixtures", res["fixtures_scored_text"])
man = {json.loads(x)["pid"]: json.loads(x) for x in open(os.path.join(E, "results", "manifest.jsonl"))}
P8 = [p for p in make_prompts(tok, wiki_paragraphs("train")) if p["L"] == 8192][:20]
for p in P8:
    assert ids_sha(p) == man[p["pid"]]["ids_sha"]


@torch.no_grad()
def stock_logits(pr, B=1):
    cache = None
    for a in range(0, len(pr["ctx_ids"]), 64):
        out = model(input_ids=torch.tensor([pr["ctx_ids"][a:a + 64]] * B, device=dev), past_key_values=cache,
                    use_cache=True, logits_to_keep=1)
        cache = out.past_key_values
    for t in pr["q_ids"]:
        out = model(input_ids=torch.tensor([[t]] * B, device=dev), past_key_values=cache, use_cache=True,
                    logits_to_keep=1)
    return out.logits[:, -1].float()


# 3. FP parity
par = []
for pr in P8[:4]:
    ref = stock_logits(pr)[0]
    c, _ = chunked_prefill(model, pr["ctx_ids"])
    s = HybridQ(model, ARMS["fp"]["cfg"])
    s.snapshot(c, record=True)
    sig, gen, stopped, ql = answer(model, s, c, pr, stops)
    d_fp = float((ql[0] - ref).abs().max())
    with torch.no_grad():  # descriptive: one-shot prefill of the whole context
        out = model(input_ids=torch.tensor([pr["ctx_ids"]], device=dev), use_cache=True, logits_to_keep=1)
        c1 = out.past_key_values
        for t in pr["q_ids"]:
            o1 = model(input_ids=torch.tensor([[t]], device=dev), past_key_values=c1, use_cache=True, logits_to_keep=1)
        d_one = float((o1.logits[0, -1].float() - ref).abs().max())
        same_one = int(o1.logits[0, -1].argmax()) == int(ref.argmax())
        del c1
    lb = stock_logits(pr, B=3)
    d_b3 = float((lb[0] - ref).abs().max())
    par.append(dict(pid=pr["pid"], maxabs_fp_vs_stock=d_fp, maxabs_oneshot_vs_chunked=d_one,
                    oneshot_same_argmax=same_one, maxabs_B3row0_vs_B1=d_b3,
                    B3_same_argmax=int(lb[0].argmax()) == int(ref.argmax()), fp_answer=scored_text(tok, gen)))
    del c
    torch.cuda.empty_cache()
res["fp_parity"] = dict(rows=par, pass_=all(r["maxabs_fp_vs_stock"] <= 1e-3 for r in par))
log("fp parity", res["fp_parity"])

# 4. s3_dec vs E-0047's implementation
import e47_ref  # noqa: E402

eos47 = set(x for x in [tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")] if isinstance(x, int) and x >= 0)
eq = []
for pr in P8[4:8]:
    fpc, lg = chunked_prefill(model, pr["ctx_ids"])
    cfg = ARMS["s3_dec"]["cfg"]
    # (a) E-0047's run_arm (verbatim copy): margin, top_rec, p_gold_first, first 6 generated ids, snapshot relerr
    r47 = e47_ref.run_arm(model, cfg, fpc, pr, lg, gen_tokens=6, eos_ids=eos47)
    # (b) E-0047's snapshot-and-step call sequence (the lines of run_arm), keeping state and logits
    s_ref = HybridQ(model, cfg)
    c_ref = clone_cache(fpc)
    s_ref.snapshot(c_ref, record=True)
    for t in pr["q_ids"]:
        l_ref = s_ref.step(torch.tensor([[t]], device=dev), c_ref)
    # (c) E-0057's s3_dec path (run57: clone, snapshot, answer())
    s_new = HybridQ(model, cfg)
    c_new = clone_cache(fpc)
    s_new.snapshot(c_new, record=True)
    sig, gen, stopped, ql = answer(model, s_new, c_new, pr, stops, gen_cap=0)  # question only (no decode)
    dl = float((ql - l_ref).abs().max())
    ds = max(float((c_new.layers[i].recurrent_states[0].float() - c_ref.layers[i].recurrent_states[0].float()).abs().max())
             for i in REC)
    # full decode of (c) for the generated-id comparison
    s2 = HybridQ(model, cfg)
    c2 = clone_cache(fpc)
    s2.snapshot(c2, record=True)
    sig2, gen2, _, _ = answer(model, s2, c2, pr, stops)
    eq.append(dict(pid=pr["pid"], maxabs_logits=dl, maxabs_state=ds, margin_47=r47["margin"], margin_57=sig2["margin"],
                   p_gold_first_47=r47["p_gold_first"], p_gold_first_57=sig2["p_gold_first"],
                   gen_47=r47["gen_ids"], gen_57_first6=gen2[:6],
                   relerr_equal=r47["state_relerr"] == s2.stats["state_relerr"]))
    del fpc, c_ref, c_new, c2
    torch.cuda.empty_cache()
res["s3_dec_vs_e47"] = dict(rows=eq, pass_=all(r["maxabs_logits"] == 0 and r["maxabs_state"] == 0 and
                                               r["margin_47"] == r["margin_57"] and r["relerr_equal"] and
                                               r["gen_47"] == r["gen_57_first6"][:len(r["gen_47"])] for r in eq))
log("s3_dec vs e47", res["s3_dec_vs_e47"]["pass_"])

# 5. 8-bit ingestion on 20 prompts at 8K
ing, ing_par = [], []
t0 = time.time()
for pr in P8:
    fpc, _ = chunked_prefill(model, pr["ctx_ids"])
    s = HybridQ(model, {})
    c = clone_cache(fpc)
    s.snapshot(c)
    _, g_fp, _, _ = answer(model, s, c, pr, stops)
    caches, rel = batched_ingest(model, pr["ctx_ids"], [ARMS["s8_ing"]["cfg"]])  # B=1, as in production
    if len(ing) < 4:  # parity: B=1 ingestion path with no rounding == the fp chunked prefill
        c0 = batched_ingest(model, pr["ctx_ids"], [{}])[0][0]
        ing_par.append(dict(pid=pr["pid"], maxabs_state=max(float((c0.layers[i].recurrent_states[0].float() - fpc.layers[i].recurrent_states[0].float()).abs().max()) for i in REC)))
        del c0
    s8 = HybridQ(model, ARMS["s8_ing"]["cfg"])
    drift = state_drift(caches[0], fpc)
    sig8, g8, _, _ = answer(model, s8, caches[0], pr, stops)
    a_fp, a8 = scored_text(tok, g_fp), scored_text(tok, g8)
    ing.append(dict(pid=pr["pid"], fp=a_fp, s8=a8, same=norm_answer(a_fp) == norm_answer(a8),
                    fp_type=classify(a_fp, pr)[0], s8_type=classify(a8, pr)[0], s8_margin=sig8["margin"],
                    s8_mean_drift=round(sum(drift.values()) / len(drift), 5),
                    s8_mean_relerr=round(sum(rel[0].values()) / len(rel[0]), 5)))
    del fpc, c, caches
    torch.cuda.empty_cache()
n_same = sum(r["same"] for r in ing)
res["ing_b1_noround_vs_fp"] = dict(rows=ing_par, pass_=all(r["maxabs_state"] == 0 for r in ing_par))
log("B=1 ingestion path without rounding vs fp", ing_par)
res["ing8_vs_fp"] = dict(rows=ing, n_same=n_same, n=len(ing), pass_=n_same >= 19, sec=round(time.time() - t0, 1))
log("8-bit ingestion", n_same, "/", len(ing))
res["all_pass"] = all(v["pass_"] for v in res.values() if isinstance(v, dict) and "pass_" in v)
json.dump(res, open(OUT, "w"), indent=1)
log("sanity all_pass", res["all_pass"])
