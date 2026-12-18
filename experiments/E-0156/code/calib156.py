"""E-0156 p1 stage 1 step 1: published-method calibration with the StateQuant repo at 71d6db6 (E-0054 clone, read only).
 STEPQuant-4 (sq.stepquant(4) -> StepQuant.finalize: lifetime x row-impact-weighted fit error, DP, 32 fp16 pivots) -> plan_STEP4.pt (+PW applied by the engine)
 PACE-4/8 (sq.pace48(paper=True) HeadMix 'retained' score, quarter of heads per layer at int8) -> pace48_masks.json
Calibration data: same 32 x 2048 WikiText-2 train windows (seed 0) as E-0067 calib_gga.py (the STEPQuant / PACE papers' own sets are not read here; listed as deviation).
usage: python calib156.py --model M --out DIR"""
import argparse, json, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import statequant as sq
p = argparse.ArgumentParser(); p.add_argument("--model", required=True); p.add_argument("--out", required=True)
p.add_argument("--n", type=int, default=32); p.add_argument("--L", type=int, default=2048); a = p.parse_args()
from datasets import load_dataset
tok = AutoTokenizer.from_pretrained(a.model)
text = "\n\n".join(t for t in load_dataset("wikitext", "wikitext-2-raw-v1", split="train")["text"] if t.strip())
ids = tok(text, return_tensors="pt").input_ids[0]
g = torch.Generator().manual_seed(0); starts = torch.randint(0, len(ids) - a.L, (a.n,), generator=g)
calib = torch.stack([ids[s:s + a.L] for s in starts.tolist()])
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa").eval()
info = {"starts": starts.tolist()}
t0 = time.time()
q = sq.stepquant(4)
q = sq.calibrate(model, q, calib, period=getattr(q, "calibration_period", 256)) or q
q.save(a.out + "/plan_STEP4.pt")
bits = torch.cat([b for b, _ in q.plan.values()])
info["step4"] = {"hist": {int(b): int((bits == b).sum()) for b in bits.unique()}, "wall_s": time.time() - t0, "bits_per_value_no_pw": q.bits_per_value(128, 128),
                 "layers": sorted(q.plan.keys())}
t0 = time.time()
q2 = sq.pace48()
q2 = sq.calibrate(model, q2, calib, period=getattr(q2, "calibration_period", 256)) or q2
masks = {str(k): v.int().tolist() for k, v in q2.masks.items()}
scores = {str(k): [float(x) for x in v] for k, v in q2.scores.items()}
json.dump({"masks": masks, "scores": scores}, open(a.out + "/pace48_masks.json", "w"))
info["pace48"] = {"wall_s": time.time() - t0, "n_hi": int(sum(sum(v) for v in masks.values())), "n_heads": int(sum(len(v) for v in masks.values()))}
try:
    info["pace48"]["report"] = str(sq.report(model, q2))[:500]
except Exception as e:
    info["pace48"]["report_err"] = repr(e)[:200]
info["peak_mem_GiB"] = torch.cuda.max_memory_allocated() / 2 ** 30
json.dump(info, open(a.out + "/calib156.json", "w"), indent=1); print(json.dumps(info)[:1500])
