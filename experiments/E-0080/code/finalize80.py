"""E-0080 tables: raw rows (mem_*.jsonl, parity_*.json) -> per_unit.jsonl, metrics.json, tables.md. E-0068's formula = memory68."""
import argparse, glob, json, os
import memory68 as M
import torch  # noqa: F401
ap = argparse.ArgumentParser(); ap.add_argument("--raw", required=True); ap.add_argument("--dest", required=True); ap.add_argument("--expect", action="store_true")
a = ap.parse_args(); GB = 2 ** 30
pc = json.load(open(f"{os.environ['E68']}/results/memory.json"))["params"]
c = M.CFG
BITS = dict(fp32=32, s8ef=40.375, pace48=6.4375)


def formula(kv, st, T, B):
    arm = dict(kv="bf16", kvb=16) if kv == "16" else dict(kv="kivi", kvb=2 if kv == "prog" else int(kv))
    wl = pc["n_lin"] * M.w_bytes_per_value(4) + pc["n_other"] * 2
    s = c["n_rec"] * c["s_heads"] * c["dk"] * c["dv"] * BITS[st] / 8
    return dict(w=wl, kv=B * c["n_att"] * M.kv_bytes_layer(arm, c["kv_heads"], c["head_dim"], T), st=B * (s + c["n_rec"] * c["conv_dim"] * 3 * 2))


rows = [json.loads(x) for f in sorted(glob.glob(a.raw + "/mem_*.jsonl")) for x in open(f)]
cells, extra, pu, md = {}, [], [], []
for r in rows:
    if r["phase"] in ("complete", "oom"):
        extra.append(r); continue
    k = (r["kv"], r["batch"], r["ctx"], bool(r["wdense"]))
    d = cells.setdefault(k, {})
    d[(r["state"], r["phase"])] = r
T = []
for (kv, B, N, wd), d in sorted(cells.items(), key=lambda z: (z[0][3], z[0][1], z[0][2], z[0][0])):
    for st in ("fp32", "s8ef", "pace48"):
        if (st, "decode") not in d:
            continue
        dec = d[(st, "decode")]
        pf = d[("pace48" if st == "pace48" else "fp32", "prefill")]["peak"]
        snap = d[("s8ef", "snapshot")]["peak"] if st == "s8ef" else 0
        early = max([d[q]["peak"] for q in (("pace48" if st == "pace48" else "fp32", "prefill_kv4_half"), ("fp32", "shrink")) if q in d] + [0])
        fo = formula(kv, st, N, B); fo_t = sum(fo.values())
        inv = dec["inv"]["items"]; res = dec["inv"]["total"]
        kvr = sum(v for k2, v in inv.items() if k2.startswith("kv_")); str_ = sum(v for k2, v in inv.items() if k2.startswith(("state", "pace", "conv")))
        w = res - kvr - str_
        tl = {}
        for k2, v in dec["trace"]["live_at_peak"].items():
            tl[k2] = v
        T.append(dict(kv=kv, state=st, ctx=N, batch=B, wdense=wd, prefill=pf, decode=dec["peak"], early=early, snapshot=snap,
                      overall=max(pf, dec["peak"], early, snap), formula=fo_t, resident=res, res_kv=kvr, res_state=str_, res_w=w, f_kv=fo["kv"], f_w=fo["w"], f_st=fo["st"],
                      tok_s=dec["tok_s"], ms=dec["ms_step"], unexpl=max(abs(dec["unexplained_peak"]), abs(dec["unexplained_rest"])), live=tl))
g = lambda x: f"{x / GB:.2f}"  # noqa: E731
idx = {(t["kv"], t["state"], t["ctx"], t["batch"], t["wdense"]): t for t in T}
md += ["## Measured peak (GiB) vs E-0068's formula", "", "| batch | ctx | KV | state | formula | prefill peak | decode peak | overall | overall/formula | decode/formula | resident (W/KV/state) | unexplained | tok/s | ms/step |", "|" + "---|" * 14]
for t in T:
    if t["wdense"]:
        continue
    md.append(f"| {t['batch']} | {t['ctx'] // 1024}K | {t['kv']} | {t['state']} | {g(t['formula'])} | {g(t['prefill'])} | {g(t['decode'])} | {g(t['overall'])} | {t['overall'] / t['formula']:.3f} | {t['decode'] / t['formula']:.3f} | "
              f"{g(t['res_w'])} / {g(t['res_kv'])} / {g(t['res_state'])} | {100 * t['unexpl']:.2f}% | {t['tok_s']:.1f} | {t['ms']:.0f} |")
    by = dict(kv=t["kv"], state=t["state"], ctx=t["ctx"], batch=t["batch"])
    for m, v in dict(peak_prefill_GiB=t["prefill"] / GB, peak_decode_GiB=t["decode"] / GB, peak_overall_GiB=t["overall"] / GB, ratio_overall=t["overall"] / t["formula"],
                     ratio_decode=t["decode"] / t["formula"], decode_tok_s=t["tok_s"], unexplained_frac=t["unexpl"]).items():
        pu.append(dict(metric=m, group=f"{t['kv']}_{t['state']}", unit=f"{t['ctx']}x{t['batch']}", value=v, by=by))
md += ["", "## KV4 -> KV2 saving (GiB): projected = formula difference", "", "| batch | ctx | state | projected | prefill | decode | overall | overall/projected | prog (overall) saving vs KV4 | prog / projected |", "|" + "---|" * 10]
use = {}
for t in T:
    if t["kv"] != "4" or t["wdense"]:
        continue
    k = (t["state"], t["ctx"], t["batch"], False)
    z, p = idx.get(("2",) + k), idx.get(("prog",) + k)
    if not z:
        continue
    pr = t["formula"] - z["formula"]
    s = dict(projected=pr / GB, prefill=(t["prefill"] - z["prefill"]) / GB, decode=(t["decode"] - z["decode"]) / GB, overall=(t["overall"] - z["overall"]) / GB,
             ratio=(t["overall"] - z["overall"]) / pr, prog=(t["overall"] - p["overall"]) / GB if p else None)
    use[f"{t['state']}_{t['ctx']}x{t['batch']}"] = s
    md.append(f"| {t['batch']} | {t['ctx'] // 1024}K | {t['state']} | {s['projected']:.2f} | {s['prefill']:.2f} | {s['decode']:.2f} | {s['overall']:.2f} | {s['ratio']:.3f} | " +
              (f"{s['prog']:.2f} | {s['prog'] / s['projected']:.3f} |" if p else "- | - |"))
md += ["", "## Transients: shrink (prog, at N/2 tokens) and S8EF snapshot (GiB)", "", "| KV | batch | ctx | phase | before | peak | after | transient over before | sec |", "|" + "---|" * 9]
for r in rows:
    if r["phase"] in ("shrink", "snapshot", "snapshot_kv16_to_kv4"):
        md.append(f"| {r['kv']} | {r['batch']} | {r['ctx'] // 1024}K | {r['phase']} | {g(r['before'])} | {g(r['peak'])} | {g(r['after'])} | {g(r['peak'] - r['before'])} | {r.get('sec', 0):.2f} |")
md += ["", "## Live at the decode / prefill peak beyond the resident tensors (MiB)", ""]
for r in rows:
    if "trace" in r and r["trace"] and r["ctx"] in (16384, 131072, 8192):
        t = r["trace"]
        md.append(f"- kv{r['kv']} B{r['batch']} {r['ctx'] // 1024}K {r['state']} {r['phase']}: peak {g(t['measured_peak'])} GiB (event replay {g(t['replayed_peak'])}), "
                  + ", ".join(f"{k} {v / 2**20:.0f}" for k, v in sorted(t["live_at_peak"].items(), key=lambda z: -z[1]) if v > 2**20))
md += ["", "## Decode with W4 unpacked once (BF16 weights, control; throughput only)", ""]
md += [f"- kv{t['kv']} {t['state']} B{t['batch']} {t['ctx'] // 1024}K: {t['tok_s']:.1f} tok/s, {t['ms']:.0f} ms/step" for t in T if t["wdense"]]
md += ["", "## Out of memory / incomplete", ""] + [f"- kv{r['kv']} B{r['batch']}{' wdense' if r['wdense'] else ''}: {r['phase']} {r.get('oom', '')[:200]}" for r in extra if r["phase"] == "oom"]
par = {}
for f in sorted(glob.glob(a.raw + "/parity_*.json")):
    j = json.load(open(f)); par.update(j["arms"]); steps = j["steps"]; par_meta = {k: j[k] for k in ("prompt_len", "train_idx", "w4_values_differing")}
md += ["", "## Correctness (8 prompts)", ""]
if par:
    md += [str(par_meta) + f", steps {steps}", "", "| arm | storage packed_deq vs f32: bit-identical steps / max diff | final cache values differing (K, V, state) | kernel vs dequantized: max / median diff, argmax agree | f32 vs sdpa attention: max, agree | packed vs E-0068 path: max / p99 / median diff, agree | flips | max sdpa margin at a flip | free-run first divergence |", "|" + "---|" * 9]
    for k, v in par.items():
        x, kn, at, rg, fc = v["storage_vs_f32"], v["kernel"], v["attention_arith"], v["registered"], v["final_cache_f32_vs_packed_deq"]
        md.append(f"| {k} | {x['bit_identical_steps']:.4f} / {x['max_logit_diff']:.4g} | {fc['k_diff']}, {fc['v_diff']}, {fc['state_diff']} | {kn['max_logit_diff']:.3g} / {kn['median_max_logit_diff']:.3g}, {kn['argmax_agree']:.4f} | {at['max_logit_diff']:.3g}, {at['argmax_agree']:.4f} | "
                  f"{rg['max_logit_diff']:.3g} / {rg['p99']:.3g} / {rg['median_max_logit_diff']:.3g}, {rg['argmax_agree']:.4f} | {len(rg['flips'])} | {max([z['ref_margin'] for z in rg['flips']], default=0):.3g} | {v['free_first_divergence']} |")
        for n, q in (("argmax_agree", rg["argmax_agree"]), ("storage_bit_identical", x["bit_identical_steps"]), ("max_logit_diff", rg["max_logit_diff"])):
            pu.append(dict(metric=n, group=k.replace("kv", "", 1), unit="parity", value=q, by=dict(kv=k.split("_")[0][2:], state=k.split("_")[1])))
open(a.dest + "/per_unit.jsonl", "w").write("".join(json.dumps(x) + "\n" for x in pu))
open(a.dest + "/tables.md", "w").write("\n".join(md) + "\n")
json.dump(dict(cells=T, kv4_to_kv2=use, n_cells=len(T), incomplete=[r for r in extra if r["phase"] == "oom"]), open(a.dest + "/metrics.json", "w"), indent=1)
if a.expect:
    want = {(k, s, n, b) for k in ("16", "4", "2", "prog") for s in BITS for n in M.SEQ for b in (1, 4, 16)}
    oom = {(r["kv"], r["batch"]) for r in extra if r["phase"] == "oom"}
    miss = [w for w in want if (w[0], w[1], w[2], w[3], False) not in idx and (w[0], w[3]) not in oom]
    assert not miss, miss
    assert len(par) == 12, sorted(par)
print("cells", len(T), "max unexplained", max(t["unexpl"] for t in T), "parity arms", len(par))
