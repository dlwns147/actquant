"""GGA@44's per-head candidate costs (not saved by E-0067): E-0067/code/calib_gga.py's calibration re-run, costs kept.
Also PACE48's eight-bit masks, calibrated as E-0067 does. Writes results/gga_costs.pt, results/pace_masks.pt."""
import json, os, torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
import statequant as sq, arms as A64
M = os.environ["M4B"]
tok = AutoTokenizer.from_pretrained(M)
model = AutoModelForCausalLM.from_pretrained(M, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa").eval()
wt = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")["text"]
q, rep = A64.pace48_int8buf(model, tok("".join(wt), return_tensors="pt").input_ids[0][:8 * 2048].view(8, 2048))
masks = {int(k): v.cpu() for k, v in q.masks.items()}
torch.save(masks, "results/pace_masks.pt")
print("pace 8-bit heads per layer", {k: (int(v.sum()), v.numel()) for k, v in masks.items()}, flush=True)
text = "\n\n".join(t for t in load_dataset("wikitext", "wikitext-2-raw-v1", split="train")["text"] if t.strip())
ids = tok(text, return_tensors="pt").input_ids[0]
starts = json.load(open(os.environ["E67"] + "/results/gga_plan.json"))["starts"]
g = sq.gga(4)
g.calibrate_model(model, torch.stack([ids[s:s + 2048] for s in starts]))
old = torch.load(os.environ["E67"] + "/results/gga_plan.pt", map_location="cpu")["plan"]
bn, bo = (torch.cat([p[k][0].cpu() for k in sorted(p)]) for p in (g.plan, old))
dw = max(float((g.plan[k][1].cpu() - old[k][1]).abs().max()) for k in old)
print(f"plan vs frozen: {int((bn != bo).sum())} of {len(bo)} heads differ; max |dw| {dw:.2e}")
torch.save(dict(cost=g.costs.cpu(), candidates=g.candidates, names=sorted(g.plan), plan_new=bn, plan_frozen=bo, dw=dw), "results/gga_costs.pt")
