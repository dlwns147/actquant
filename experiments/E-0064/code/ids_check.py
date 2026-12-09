"""E-0064 300-id check + loader check (prereg code change i). Reads ids only; no verdict question is loaded or run.
- the 300 draw ids are recomputed from E-0063's rule (pool = GSM8K test minus E-0054's subset / rows minus E-0061's
  GSM8K rows; random.Random(63063).sample(pool, 300)) and must equal verdict_draw.json's draw_ids;
- 300 unique ids in [0, 1319), disjoint from E-0054's 200 and E-0061's rows;
- loader: test[0] (known question, not a draw id) read through items.load and checked (question head, gold 18).
Writes results/smoke/ids_check.json."""
import glob, json, random, sys
import items as I

ROOT = "/SSD/actquant_rloop/work/rloop"
draw = I.ids_for("test")
e54 = set(json.load(open("/SSD/actquant_rloop/E-0054/hybridquant/results/gsm8k_subset200.json"))["indices"][:200])
rows54 = {json.loads(l)["idx"] for f in glob.glob(f"{ROOT}/experiments/E-0054/results/gsm8k/*.jsonl") for l in open(f) if l.strip()}
e61 = {json.loads(l)["idx"] for f in glob.glob(f"{ROOT}/experiments/E-0061/results/**/rows_gsm8k.jsonl", recursive=True)
       for l in open(f) if l.strip()}
pool = sorted(set(range(1319)) - e54 - rows54 - e61)
re_draw = sorted(random.Random(63063).sample(pool, 300))
lc = I.check_loader()
res = {"n_ids": len(draw), "n_unique": len(set(draw)), "in_range": all(0 <= i < 1319 for i in draw),
       "pool_size": len(pool), "redraw_equal": re_draw == sorted(draw),
       "overlap_E0054_subset": len(set(draw) & e54), "overlap_E0054_rows": len(set(draw) & rows54),
       "overlap_E0061_rows": len(set(draw) & e61), "known_question_not_in_draw": I.KNOWN["idx"] not in set(draw),
       "loader": lc}
res["pass"] = bool(res["n_ids"] == res["n_unique"] == 300 and res["in_range"] and res["redraw_equal"]
                   and res["overlap_E0054_subset"] == res["overlap_E0054_rows"] == res["overlap_E0061_rows"] == 0
                   and res["known_question_not_in_draw"] and lc["pass"])
json.dump(res, open(f"{ROOT}/experiments/E-0064/results/smoke/ids_check.json", "w"), indent=1)
print(json.dumps(res, indent=1))
sys.exit(0 if res["pass"] else 1)
