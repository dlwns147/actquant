"""Summarize results/step1/stats.json -> results/step1/summary.json (+ printed table).

Per full-attention layer j and weight setting (16 = BF16, 3 = base3), over the 32 prompts:
 top-4 entries (most frequent (token, channel) pairs), mean |h| at the top-1 / top-4, max|h| / rms(h),
 share of h_j at the top-4 entries written by (a) the GDN out_proj of j-1, (b) the down_proj of j-1, (c) all earlier
 layers + embedding (direct decomposition, signed sum / h), ablation reductions of j-1 out_proj / down_proj,
 sink mass on token 0 and on the spike tokens; base3 distortion: relative change of h_j at the BF16 top-4 entries is
 not available per entry (different forward), so we compare top-4 magnitude and whether the top-4 (token, channel)
 sets coincide.
"""
import collections
import json
import os
import statistics as st
import sys

R = sys.argv[1] if len(sys.argv) > 1 else "results/step1"
S = json.load(open(os.path.join(R, "stats.json")))
ATT = S["layout"]["full_attention"]
out = {"layout": S["layout"], "T": S["T"], "writer_summary": S["writer_summary"], "layers": {}}
for j in ATT:
    row = {}
    for b, rows in S["per_bits"].items():
        L = [r["layers"][str(j)] for r in rows]
        coords = collections.Counter((t, c) for x in L for t, c, _ in x["top4"])
        top1 = [abs(x["top4"][0][2]) for x in L]
        top4m = [st.mean(abs(v) for _, _, v in x["top4"]) for x in L]
        sh_out, sh_down, sh_prev = [], [], []
        for x in L:
            tot = [t[2] for t in x["top4"]]
            d = x["decomposition"]
            for e in range(4):
                h = tot[e]
                sh_out.append(d["mixer"][str(j - 1)][e] / h)
                sh_down.append(d["mlp"][str(j - 1)][e] / h)
                sh_prev.append(1 - (d["mixer"][str(j - 1)][e] + d["mlp"][str(j - 1)][e]) / h)
        # largest single writer (layer, tensor) of the top-1 entry, by signed share
        wr = collections.Counter()
        for x in L:
            d, h = x["decomposition"], x["top4"][0][2]
            cands = [(d["mixer"][l][0] / h, f"{l}.mixer") for l in d["mixer"]] + \
                    [(d["mlp"][l][0] / h, f"{l}.down_proj") for l in d["mlp"]] + [(d["emb"][0] / h, "emb")]
            wr[max(cands)[1]] += 1
        row[b] = dict(top_coords=[[list(k), v] for k, v in coords.most_common(6)],
                      top1_abs_mean=st.mean(top1), top4_abs_mean=st.mean(top4m),
                      max_over_rms_mean=st.mean(x["channel_max_rms"] for x in L),
                      share_prev_out_proj=st.mean(sh_out), share_prev_down_proj=st.mean(sh_down),
                      share_earlier=st.mean(sh_prev), top1_largest_writer=wr.most_common(4),
                      abl_red_out_proj=st.mean(x["ablation"]["out_proj"]["reduction"] for x in L),
                      abl_red_down_proj=st.mean(x["ablation"]["down_proj"]["reduction"] for x in L),
                      sink0=st.mean(x["sink"]["sink0"] for x in L),
                      sink_spike_tokens=st.mean(x["sink"]["spike_tokens"] for x in L))
    if "16" in row and "3" in row:
        same = []
        for r16, r3 in zip(S["per_bits"]["16"], S["per_bits"]["3"]):
            a = {(t, c) for t, c, _ in r16["layers"][str(j)]["top4"]}
            b = {(t, c) for t, c, _ in r3["layers"][str(j)]["top4"]}
            same.append(len(a & b) / 4)
        row["top4_overlap_16_vs_3"] = st.mean(same)
        row["top4_mag_ratio_3_over_16"] = row["3"]["top4_abs_mean"] / row["16"]["top4_abs_mean"]
    out["layers"][str(j)] = row
json.dump(out, open(os.path.join(R, "summary.json"), "w"), indent=1)
for j in ATT:
    r = out["layers"][str(j)]
    for b in S["per_bits"]:
        x = r[b]
        print(f"L{j:2d} b{b:>2} top {x['top_coords'][:3]} |top1| {x['top1_abs_mean']:.1f} max/rms {x['max_over_rms_mean']:.1f} "
              f"share out {x['share_prev_out_proj']:.2f} down {x['share_prev_down_proj']:.2f} earlier {x['share_earlier']:.2f} "
              f"abl out {x['abl_red_out_proj']:.2f} down {x['abl_red_down_proj']:.2f} sink0 {x['sink0']:.3f} "
              f"spk {x['sink_spike_tokens']:.3f} writer {x['top1_largest_writer'][:2]}")
    if "top4_overlap_16_vs_3" in r:
        print(f"    top4 overlap 16 vs 3 {r['top4_overlap_16_vs_3']:.2f}  mag ratio {r['top4_mag_ratio_3_over_16']:.2f}")
