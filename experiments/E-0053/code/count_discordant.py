"""E-0053 item (2) + sanity: discordant counts and class pile-up from stored outputs.

Sources (copied read-only from ai_cluster_23 to /SSD/actquant_rloop/E-0053):
  rename/Qwen3-8B_<arm>.jsonl : R17 L40S rename probe, unique questions, map k=0 = original labels.
                                arms fp16, finals_7 (knap 5.155), finals_13 (knap 5.762), s0le_3, s0le_6.
  a100/<arm>/icl_*.jsonl       : A100 HELMET-200 verdict rows (knap_7/13, s0le_3/6; fp16_50 = first 50 rows only).
Output: results/discordant.json, results/per_unit.jsonl, results/discordant_items.jsonl
"""
import json, os, sys, collections, math

D = "/SSD/actquant_rloop/E-0053"
OUT = sys.argv[1] if len(sys.argv) > 1 else "experiments/E-0053/results"
TASKS = ["icl_trec_coarse", "icl_trec_fine", "icl_banking77", "icl_clinic150"]
BUD = {"5.155": {"knap": "finals_7", "s0le": "s0le_3"}, "5.762": {"knap": "finals_13", "s0le": "s0le_6"}}
A100 = {"5.155": {"knap": "knap_7", "s0le": "s0le_3"}, "5.762": {"knap": "knap_13", "s0le": "s0le_6"}}
PAIRS = [("knap", "fp16"), ("knap", "s0le"), ("s0le", "fp16")]


def load_r17(arm):
    out = {}
    for l in open(f"{D}/rename/Qwen3-8B_{arm}.jsonl"):
        r = json.loads(l)
        m = {}
        for q in r["recs"]:
            m0 = [x for x in q["maps"] if x["k"] == 0][0]
            m[q["h"]] = dict(gold=m0["gold"], pred=m0["pred"], ok=m0["ok"], n_tok=m0["n_tok"])
        out[r["task"]] = m
    return out


def load_a100(arm, task):
    rows = [json.loads(l) for l in open(f"{D}/a100/{arm}/{task}.jsonl")]
    return rows


def pile(preds):
    c = collections.Counter(preds)
    n = sum(c.values())
    top = c.most_common()
    return dict(n=n, n_classes=len(c), top1_share=(top[0][1] / n) if n else None,
                top2_share=(sum(v for _, v in top[:2]) / n) if n else None, top=top[:5])


def main():
    os.makedirs(OUT, exist_ok=True)
    r17 = {a: load_r17(a) for a in ["fp16", "finals_7", "finals_13", "s0le_3", "s0le_6"]}
    res = {"r17_map0": {}, "a100_rows": {}, "sanity": {}}
    per_unit, items = [], []
    # ---- sanity: R17 trec_coarse accuracy over unique questions
    for a in r17:
        t = r17[a]["icl_trec_coarse"]
        res["sanity"][f"r17_trec_coarse_acc_{a}"] = sum(v["ok"] for v in t.values()) / len(t)
    # ---- R17 map0 (unique questions, three arms)
    for task in TASKS:
        for b, arms in BUD.items():
            A = {"fp16": r17["fp16"][task], "knap": r17[arms["knap"]][task], "s0le": r17[arms["s0le"]][task]}
            hs = sorted(set(A["fp16"]) & set(A["knap"]) & set(A["s0le"]))
            gold_cls = collections.Counter(A["fp16"][h]["gold"] for h in hs)
            cell = {"n": len(hs), "acc": {k: sum(A[k][h]["ok"] for h in hs) / len(hs) for k in A},
                    "n_gold_classes": len(gold_cls), "gold_top1_share": gold_cls.most_common(1)[0][1] / len(hs),
                    "pairs": {}}
            for x, y in PAIRS:
                xo = [h for h in hs if A[x][h]["ok"] == 1 and A[y][h]["ok"] == 0]
                yo = [h for h in hs if A[y][h]["ok"] == 1 and A[x][h]["ok"] == 0]
                bothwrong_diff = [h for h in hs if A[x][h]["ok"] == 0 and A[y][h]["ok"] == 0 and A[x][h]["pred"] != A[y][h]["pred"]]
                # predictions on discordant items: the WRONG arm's prediction (where does the loser go?)
                # and the class each arm predicts on all items where predictions differ
                diffpred = [h for h in hs if A[x][h]["pred"] != A[y][h]["pred"]]
                cell["pairs"][f"{x}-{y}"] = {
                    f"{x}_only": len(xo), f"{y}_only": len(yo), "net": len(xo) - len(yo), "discordant": len(xo) + len(yo),
                    "both_wrong_diff_pred": len(bothwrong_diff), "pred_differs": len(diffpred),
                    f"{y}_wrong_pred_on_{x}_only": pile([A[y][h]["pred"] for h in xo]),
                    f"{x}_wrong_pred_on_{y}_only": pile([A[x][h]["pred"] for h in yo]),
                    f"{x}_pred_where_differs": pile([A[x][h]["pred"] for h in diffpred]),
                    f"{y}_pred_where_differs": pile([A[y][h]["pred"] for h in diffpred]),
                    "gold_on_discordant": pile([A[x][h]["gold"] for h in xo + yo]),
                }
                for h in xo + yo:
                    items.append(dict(source="r17_map0", task=task, budget=b, pair=f"{x}-{y}", h=h,
                                      gold=A[x][h]["gold"], winner=x if h in xo else y,
                                      pred={k: A[k][h]["pred"] for k in A}, n_tok={k: A[k][h]["n_tok"] for k in A}))
                for k, v in ((f"{x}_only", len(xo)), (f"{y}_only", len(yo)), ("net", len(xo) - len(yo))):
                    per_unit.append(dict(metric=f"disc_{k.split('_')[-1] if k=='net' else 'only'}", group=f"{x}-{y}",
                                         unit=f"{task}|{b}|{k}", value=v,
                                         by={"task": task, "budget": b, "arm": k}))
            res["r17_map0"][f"{task}|{b}"] = cell
    # ---- A100 verdict rows: knap vs s0le (200 rows, duplicates kept, as in the archive), fp16 first 50
    for b, arms in A100.items():
        tot_k = tot_s = 0
        for task in TASKS:
            K = load_a100(arms["knap"], task); S = load_a100(arms["s0le"], task); F = load_a100("fp16_50", task)
            assert all(k["input_sha256"] == s["input_sha256"] for k, s in zip(K, S))
            ko = [i for i, (k, s) in enumerate(zip(K, S)) if k["score"] == 1 and s["score"] == 0]
            so = [i for i, (k, s) in enumerate(zip(K, S)) if s["score"] == 1 and k["score"] == 0]
            uk = len({K[i]["input_sha256"] for i in ko}); us = len({K[i]["input_sha256"] for i in so})
            fmap = {f["input_sha256"]: f for f in F}
            tot_k += len(ko); tot_s += len(so)
            res["a100_rows"][f"{task}|{b}"] = {
                "n_rows": len(K), "n_unique": len({k["input_sha256"] for k in K}),
                "acc_knap": sum(k["score"] for k in K) / len(K), "acc_s0le": sum(s["score"] for s in S) / len(S),
                "knap_only_rows": len(ko), "s0le_only_rows": len(so), "knap_only_unique": uk, "s0le_only_unique": us,
                "s0le_wrong_pred_on_knap_only": pile([S[i]["parsed_output"] for i in ko]),
                "knap_wrong_pred_on_s0le_only": pile([K[i]["parsed_output"] for i in so]),
                "fp16_50_overlap_rows": sum(1 for k in K if k["input_sha256"] in fmap),
                "gen_tokens": {"knap": collections.Counter(k["generated_tokens"] for k in K).most_common(4),
                               "s0le": collections.Counter(s["generated_tokens"] for s in S).most_common(4)},
            }
        res["sanity"][f"a100_icl4_knap_only_rows_{b}"] = tot_k
        res["sanity"][f"a100_icl4_s0le_only_rows_{b}"] = tot_s
    json.dump(res, open(f"{OUT}/discordant.json", "w"), indent=1)
    with open(f"{OUT}/per_unit.jsonl", "w") as f:
        for r in per_unit:
            f.write(json.dumps(r) + "\n")
    with open(f"{OUT}/discordant_items.jsonl", "w") as f:
        for r in items:
            f.write(json.dumps(r) + "\n")
    print(json.dumps(res["sanity"], indent=1))


if __name__ == "__main__":
    main()
