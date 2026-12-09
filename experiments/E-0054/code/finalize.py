"""E-0054 finalize: raw outputs under ROOT (results/ or results/smoke/) -> per_unit.jsonl, outputs.jsonl, metrics.json,
acceptance.md.

  python code/finalize.py --root experiments/E-0054/results [--require-full]

Acceptance (prereg Threshold basis): reproduced value inside the published value's binomial 95% interval at the
published n (p +- 1.96 sqrt(p(1-p)/n)); PPL within 2 %. Published rows of the hybridquant repo (same 200 GSM8K problems,
same 50 NIAH prompts) are also compared per unit (paired), as a check on where a gap comes from.
Resident bytes: codes (bits/8 per value) + scale and zero point per 128-group (fp16 each) + error-feedback residual
(fp32 per state value, as hybridquant stores it); fp KV in bf16, fp recurrent state in fp32 (transformers keeps it fp32).
statequant arms: sq.report's resident bits per state value (payload + decode buffer) x state values.
"""
import argparse, base64, glob, json, math, os, zlib
import numpy as np

HQ = "/SSD/actquant_rloop/E-0054/hybridquant/results"
E49 = "/SSD/actquant_rloop/work/rloop/experiments/E-0049/results/tf"
MODELS = {"4b": "/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B", "2b": "/SSD/huggingface/Qwen/Qwen3.5-2B"}
GSM_ARMS = {"fp": (16, 16, False), "kv4": (4, 16, False), "s8": (16, 8, False), "s8ef": (16, 8, True), "joint": (4, 8, True)}
ARM_NAME = {"s8ef": "s8ef = state-only S8 + error feedback, BF16 KV (the paper's state-only arm)",
            "joint": "joint KV4/S8 + error feedback (registered arm; the paper reports no joint GSM8K value)"}
BYTES_BASIS = "packing-formula estimate (codes + scales + buffers by the format's bit layout), NOT measured residency"
PUB = {  # published values (prereg Premises), n
    ("gsm8k", "4b", "fp"): (0.600, 200), ("gsm8k", "4b", "kv4"): (0.595, 200), ("gsm8k", "4b", "s8"): (0.345, 200),
    ("gsm8k", "4b", "s8ef"): (0.600, 200), ("niah16k", "4b", "kv2"): (0.92, 50), ("ppl32k", "4b", "pace48"): (7.687, None)}
PUB_LABEL = {"fp": "Kfp_Vfp_Sfp", "kv4": "Kint4g128_Vint4g128_Sfp", "s8": "Kfp_Vfp_Sint8g128", "s8ef": "Kfp_Vfp_Sint8g128ef",
             "kv2": "Kint2g128_Vint2g128_Sfp"}

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--require-full", action="store_true")
a = ap.parse_args()
R = a.root


def jl(path):
    return [json.loads(l) for l in open(path) if l.strip()] if os.path.exists(path) else []


def sizes(m):
    c = json.load(open(MODELS[m] + "/config.json"))
    c = c.get("text_config", c)
    lt = c["layer_types"]
    La, Lg = lt.count("full_attention"), lt.count("linear_attention")
    return dict(kv_per_token=2 * La * c["num_key_value_heads"] * c["head_dim"],
                state_elems=Lg * c["linear_num_value_heads"] * c["linear_key_head_dim"] * c["linear_value_head_dim"])


def hq_bytes(m, kv_bits, st_bits, ef, T):
    s = sizes(m)
    kv = s["kv_per_token"] * T * (2 if kv_bits >= 16 else kv_bits / 8 + 4 / 128)
    st = s["state_elems"] * (4 if st_bits >= 16 else st_bits / 8 + 4 / 128) + (s["state_elems"] * 4 if ef else 0)
    return dict(kv_bytes=kv, state_bytes=st, total_bytes=kv + st, T=T, basis=BYTES_BASIS)


def ci(p, n):
    h = 1.96 * math.sqrt(p * (1 - p) / n)
    return p - h, p + h


per_unit, outputs, metrics, acc_rows = [], [], {}, []


def unit(metric, group, u, v, **by):
    per_unit.append(dict(metric=metric, group=group, unit=u, value=float(v), by=by))


# ---------------------------------------------------------------- GSM8K
pub_gsm = {}
for fn in ("r2_gsm8k_4b.jsonl", "r3_gsm8k_s8ef_4b.jsonl"):
    for r in jl(f"{HQ}/{fn}"):
        if r["seed"] == 0:
            pub_gsm[(r["label"], r["idx"])] = r
for m in MODELS:
    for arm, (kb, sb, ef) in GSM_ARMS.items():
        rows = jl(f"{R}/gsm8k/{m}_{arm}.jsonl")
        if not rows:
            if arm == "joint":
                acc_rows.append(dict(baseline=f"HybridQuant GSM8K {ARM_NAME[arm]}", model=m, published=None, ours=float("nan"), n=0, interval=None, reproduced=None, note="not run"))
            continue
        g = f"{m}_{arm}"
        for r in rows:
            by = dict(model=m, arm=arm, task="gsm8k", length="gen<=4096")
            unit("gsm8k_correct", g, f"gsm8k_{r['idx']}", r["correct"], **by)
            unit("gsm8k_gen_tokens", g, f"gsm8k_{r['idx']}", r["n_tokens"], **by)
            text = zlib.decompress(base64.b64decode(r["text_zlib_b64"])).decode()
            outputs.append(dict(task="gsm8k", model=m, arm=arm, unit=r["idx"], gold=r["gold"], answer=r["answer"],
                                correct=r["correct"], n_tokens=r["n_tokens"], hit_cap=r["hit_budget"],
                                repeat_ratio=r["repeat_ratio"], tail=text[-300:], has_boxed="\\boxed" in text,
                                failure=("correct" if r["correct"] else "cap_hit_no_answer" if r["answer"] is None and r["hit_budget"]
                                         else "no_answer" if r["answer"] is None else
                                         "loop" if r["repeat_ratio"] > 0.5 else "wrong_answer")))
        n = len(rows); acc = sum(r["correct"] for r in rows) / n
        mt = dict(acc=acc, n=n, arm_meaning=ARM_NAME.get(arm, arm), mean_tokens=float(np.mean([r["n_tokens"] for r in rows])),
                  cap_hits=sum(r["hit_budget"] for r in rows), no_answer=sum(r["answer"] is None for r in rows),
                  mean_repeat_ratio=float(np.mean([r["repeat_ratio"] for r in rows])),
                  bytes_at_T4096=hq_bytes(m, kb, sb, ef, 4096))
        if m == "4b" and arm in PUB_LABEL:
            pr = [pub_gsm.get((PUB_LABEL[arm], r["idx"])) for r in rows]
            pr_ok = [(r["correct"], p["correct"]) for r, p in zip(rows, pr) if p]
            if pr_ok:
                b = sum(1 for x, y in pr_ok if x and not y); c = sum(1 for x, y in pr_ok if y and not x)
                mt["paired_vs_published_rows"] = dict(n=len(pr_ok), ours=sum(x for x, _ in pr_ok) / len(pr_ok),
                                                      published=sum(y for _, y in pr_ok) / len(pr_ok),
                                                      ours_only_correct=b, published_only_correct=c,
                                                      published_mean_tokens=float(np.mean([p["n_tokens"] for p in pr if p])),
                                                      published_cap_hits=sum(p["hit_budget"] for p in pr if p))
        metrics[f"gsm8k/{g}"] = mt
        key = ("gsm8k", m, arm)
        if key in PUB:
            p, pn = PUB[key]; lo, hi = ci(p, pn)
            acc_rows.append(dict(baseline=f"HybridQuant GSM8K {ARM_NAME.get(arm, arm)}", model=m, published=p, ours=acc, n=n,
                                 interval=[lo, hi], reproduced=(lo <= acc <= hi) if n >= pn or not a.require_full else None,
                                 note="" if n >= pn else f"smoke n={n}"))
        else:
            acc_rows.append(dict(baseline=f"HybridQuant GSM8K {ARM_NAME.get(arm, arm)}", model=m, published=None, ours=acc, n=n,
                                 interval=None, reproduced=None, note="new, unscored: no published joint GSM8K value" if arm == "joint" else "no published 2B value"))

# ---------------------------------------------------------------- NIAH
pub_niah = {(r["label"], r["depth"], r["idx"]): r for r in jl(f"{HQ}/r2_niah_4b.jsonl") if r["context_len"] == 16384}
for m in MODELS:
    rows = jl(f"{R}/niah/{m}.jsonl")
    for arm, lab in (("fp", "Kfp_Vfp_Sfp"), ("kv2", "Kint2g128_Vint2g128_Sfp")):
        rr = [r for r in rows if r["label"] == lab and r["context_len"] == 16384]
        if not rr:
            continue
        g = f"{m}_niah_{arm}"
        for r in rr:
            u = f"niah16k_d{r['depth']}_{r['idx']}"
            unit("niah_correct", g, u, r["correct"], model=m, arm=arm, task="niah", length="16384")
            outputs.append(dict(task="niah", model=m, arm=arm, unit=u, code=r["code"], answer=r["answer"], correct=r["correct"],
                                n_filler_tokens=r["n_filler_tokens"]))
        acc = sum(r["correct"] for r in rr) / len(rr)
        mt = dict(acc=acc, n=len(rr), by_depth={str(d): float(np.mean([r["correct"] for r in rr if r["depth"] == d]))
                                                 for d in sorted({r["depth"] for r in rr})},
                  bytes_at_T16384=hq_bytes(m, 2 if arm == "kv2" else 16, 16, False, 16384))
        if m == "4b" and arm in PUB_LABEL:
            pp = [(r["correct"], pub_niah[(lab, r["depth"], r["idx"])]["correct"]) for r in rr
                  if (lab, r["depth"], r["idx"]) in pub_niah]
            same_code = sum(1 for r in rr if (lab, r["depth"], r["idx"]) in pub_niah
                            and pub_niah[(lab, r["depth"], r["idx"])]["code"] == r["code"])
            mt["paired_vs_published_rows"] = dict(n=len(pp), same_needle_code=same_code,
                                                  ours=float(np.mean([x for x, _ in pp])) if pp else None,
                                                  published=float(np.mean([y for _, y in pp])) if pp else None)
        metrics[f"niah16k/{g}"] = mt
        key = ("niah16k", m, arm)
        if key in PUB:
            p, pn = PUB[key]; lo, hi = ci(p, pn)
            acc_rows.append(dict(baseline="HybridQuant NIAH 16K KV2", model=m, published=p, ours=acc, n=len(rr), interval=[lo, hi],
                                 reproduced=(lo <= acc <= hi) if len(rr) >= pn or not a.require_full else None,
                                 note="" if len(rr) >= pn else f"smoke n={len(rr)}"))
        elif arm == "kv2":
            acc_rows.append(dict(baseline="HybridQuant NIAH 16K KV2", model=m, published=None, ours=acc, n=len(rr),
                                 interval=None, reproduced=None, note="no published 2B value"))

# ---------------------------------------------------------------- PACE 32K PPL
for m in MODELS:
    rows = jl(f"{R}/pace/{m}.jsonl")
    for pre in ("none", "pace48"):
        w = [r for r in rows if r["preset"] == pre and r["kind"] == "window"]
        s = [r for r in rows if r["preset"] == pre and r["kind"] == "summary"]
        if not w:
            continue
        g = f"{m}_ppl32k_{pre}"
        for r in w:
            unit("ppl32k_window_nll", g, f"wt103test_w{r['window']}", r["nll"], model=m, arm=pre, task="ppl", length=str(r["seq"]))
        st = sizes(m)["state_elems"]
        mt = dict(ppl=s[-1]["ppl"] if s else None, windows=len(w), per_window_ppl=[r["ppl"] for r in w])
        if s and pre == "pace48":
            mt["resident_bits_per_state_value"] = s[-1]["report"].get("resident_bits_per_value")
            mt["state_bytes"] = mt["resident_bits_per_state_value"] * st / 8
            mt["bytes_basis"] = BYTES_BASIS
        metrics[f"ppl32k/{g}"] = mt
        if pre == "pace48" and s:
            p = PUB[("ppl32k", "4b", "pace48")][0] if m == "4b" else None
            acc_rows.append(dict(baseline="PACE-4/8 32K PPL, LOCAL preset (int4 key buffer, 6.80 b; the paper's 6.82-b variant, NOT the 7.687 / 6.44-b cell)", model=m, published=None, ours=s[-1]["ppl"], n=len(w),
                                 interval=None, reproduced=None, note="not compared to 7.687 (different configuration)"))

# PACE published configuration (int8 k/v buffer, 6.44 resident bits; PACE Table 2: FP 7.713, PACE-4/8 7.687), exec_3
PUB_FP, PUB_PACE = 7.713, 7.687
for m in MODELS:
    rows = [r for fn in sorted(glob.glob(f"{R}/pace_pub/{m}*.jsonl")) for r in jl(fn)]
    for var in sorted({r["variant"] for r in rows}):
        sm = {r["preset"]: r for r in rows if r["variant"] == var and r["kind"] == "summary"}
        for pre, pubv in (("none", PUB_FP), ("pace48_int8buf", PUB_PACE), ("pace48", None)):
            if pre not in sm:
                continue
            r = sm[pre]
            for w in [x for x in rows if x["variant"] == var and x["preset"] == pre and x["kind"] == "window"]:
                unit("ppl32k_pub_window_nll", f"{m}_pub_{var}_{pre}", f"wt103test_{var}_w{w['window']}", w["nll"], model=m, arm=pre, task="ppl", length="32768")
            metrics[f"ppl32k_pub/{m}_{var}_{pre}"] = dict(ppl=r["ppl"], windows=r["windows"], resident_bits=r["resident_bits"], bytes_basis=BYTES_BASIS)
            p = pubv if m == "4b" else None
            if pre == "pace48": p = None
            ok = (p * 0.98 <= r["ppl"] <= p * 1.02) if p else None
            acc_rows.append(dict(baseline=f"PACE published cfg ({'BF16 control' if pre == 'none' else 'PACE-4/8 int8 buffer, %.2f resident b (formula)' % r['resident_bits'] if pre == 'pace48_int8buf' else 'local int4-key-buffer preset, %.2f b (formula), not the 7.687 cell' % r['resident_bits']}), protocol {var}", model=m, published=p, ours=r["ppl"], n=r["windows"],
                                 interval=[p * 0.98, p * 1.02] if p else None, reproduced=ok,
                                 note="" if p else "new (no published 2B value), unscored"))

# ---------------------------------------------------------------- trace NLL (4B, E-0049 traces)
rows = [r for f in sorted(glob.glob(f"{R}/trace/*.jsonl")) for r in jl(f)]
e49 = {(r["idx"]): r for f in sorted(glob.glob(f"{E49}/shard*.jsonl")) for r in jl(f) if r["arm"] == "gga4"}
e49fp = {(r["idx"]): r for f in sorted(glob.glob(f"{E49}/shard*.jsonl")) for r in jl(f) if r["arm"] == "fp"}
for arm in ("fp", "gga4", "stepquant4"):
    rr = [r for r in rows if r["arm"] == arm]
    if not rr:
        continue
    g = f"4b_trace_{arm}"
    for r in rr:
        unit("trace_nll", g, f"math500_{r['idx']}", r["nll"], model="4b", arm=arm, task="math500_trace", length=str(r["n_tok"]))
    mt = dict(mean_nll=float(np.mean([r["nll"] for r in rr])), n=len(rr),
              mean_top1_tgt=float(np.mean([r["top1_tgt"] for r in rr])),
              resident_bits_per_state_value=rr[0].get("resident_bits_per_value"))
    ref = e49 if arm != "fp" else e49fp
    d = [r["nll"] - ref[r["idx"]]["nll"] for r in rr if r["idx"] in ref and ref[r["idx"]]["n_tok"] == r["n_tok"]]
    if d:
        rng = np.random.default_rng(0); bs = [np.mean(rng.choice(d, len(d))) for _ in range(2000)]
        mt[f"minus_E0049_{'gga4' if arm != 'fp' else 'fp'}"] = dict(mean=float(np.mean(d)), n=len(d),
                                                                    ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
    for r in rr:
        if r["idx"] in e49:
            unit("trace_nll", "4b_trace_E0049_gga4", f"math500_{r['idx']}", e49[r["idx"]]["nll"], model="4b",
                 arm="E0049_gga4", task="math500_trace", length=str(e49[r["idx"]]["n_tok"])) if arm == "fp" else None
    metrics[f"trace/{g}"] = mt
    if arm != "fp":
        acc_rows.append(dict(baseline=f"StateQuant {arm} trace NLL vs E-0049 GGA@4", model="4b", published=None,
                             ours=mt["mean_nll"], n=len(rr), interval=None, reproduced=None,
                             note=json.dumps(mt.get("minus_E0049_gga4"))))

# dedupe per_unit (the E-0049 reference rows are added once)
seen, pu = set(), []
for r in per_unit:
    k = (r["metric"], r["group"], r["unit"])
    if k not in seen:
        seen.add(k); pu.append(r)
with open(f"{R}/per_unit.jsonl", "w") as f:
    f.writelines(json.dumps(r) + "\n" for r in pu)
with open(f"{R}/outputs.jsonl", "w") as f:
    f.writelines(json.dumps(r) + "\n" for r in outputs)
metrics["bytes_label"] = BYTES_BASIS
metrics["acceptance"] = acc_rows
json.dump(metrics, open(f"{R}/metrics.json", "w"), indent=1)
with open(f"{R}/acceptance.md", "w") as f:
    f.write("| baseline | model | published | ours | n | accept interval | reproduced | note |\n|---|---|---|---|---|---|---|---|\n")
    for r in acc_rows:
        iv = f"[{r['interval'][0]:.3f}, {r['interval'][1]:.3f}]" if r["interval"] else "-"
        f.write(f"| {r['baseline']} | {r['model']} | {r['published'] if r['published'] is not None else '-'} | "
                f"{r['ours']:.4f} | {r['n']} | {iv} | {r['reproduced']} | {r['note']} |\n")
print(open(f"{R}/acceptance.md").read())
print(f"{len(pu)} per_unit rows, {len(outputs)} outputs")
