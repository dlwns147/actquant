"""[E-0109 copy of E-0067/code/calib_gga.py with --budget; nominal budget b -> B_int = b*768 - 8*32; default 4 = original]
GGA@44 calibration (arXiv 2610.39931 App. B.3): 32 WikiText-2 TRAIN sequences x 2048 tokens, data sampling seed 0
(start offsets drawn uniformly from the tokenized, '\\n\\n'-joined non-empty train text by torch.Generator seed 0; the
paper does not state its sampler), one forward + backward per sequence (sum of 2047 next-token CEs), writeback adjoints
(Eq. 6), states every 8 tokens, reservoir 64 per layer (seed 0), cost Eq. 8, two-stage DP with 32 fp16 pivots at
nominal budget 4 (B_int = 4 * 768 - 8 * 32 = 2816). Writes results/gga_plan.pt and results/gga_plan.json."""
import argparse, json, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import statequant as sq
from statecodecs import bytes_formula

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--n", type=int, default=32)
p.add_argument("--L", type=int, default=2048)
p.add_argument("--out", required=True)
p.add_argument("--budget", type=int, default=4)
a = p.parse_args()
from datasets import load_dataset
tok = AutoTokenizer.from_pretrained(a.model)
text = "\n\n".join(t for t in load_dataset("wikitext", "wikitext-2-raw-v1", split="train")["text"] if t.strip())
ids = tok(text, return_tensors="pt").input_ids[0]
g = torch.Generator().manual_seed(0)
starts = torch.randint(0, len(ids) - a.L, (a.n,), generator=g)
calib = torch.stack([ids[s:s + a.L] for s in starts.tolist()])
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda",
                                             attn_implementation="sdpa").eval()
q = sq.gga(a.budget)
t0 = time.time()
q.calibrate_model(model, calib)
q.save(a.out)
bits = torch.cat([b for b, _ in q.plan.values()])
hist = {int(b): int((bits == b).sum()) for b in bits.unique()}
info = {"n_seq": a.n, "L": a.L, "starts": starts.tolist(), "wall_s": time.time() - t0, "hist": hist,
        "int_sum": int(bits[bits != 16].sum()), "n_layers": len(q.plan),
        "per_layer_mean_bits": {str(k): float(b.float().mean()) for k, (b, _) in sorted(q.plan.items())},
        "bytes_formula": bytes_formula(q.plan), "bytes_formula_pw8": bytes_formula(q.plan, pw_m=8),
        "statequant_bits_per_value": q.bits_per_value(128, 128),
        "paper_table2_4B_GGA@44": {"2": 369, "4": 139, "6": 151, "8": 77, "16": 32},
        "budget": a.budget, "paper_table3_4B_GGA@44_bpv": 4.753, "paper_table3_4B_GGA@44+PW_bpv": 5.784,
        "peak_mem_GiB": torch.cuda.max_memory_allocated() / 2 ** 30}
json.dump(info, open(a.out.replace(".pt", ".json"), "w"), indent=1)
print(json.dumps(info)[:1500])
