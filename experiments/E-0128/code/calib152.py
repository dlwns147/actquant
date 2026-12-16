"""E-0128 p52: COPY of calib119.py; only change: WIDTHS includes 3 (same seed-0 WikiText-2 sample, same Eq. 8 cost). """
"""E-0128 p35: COPY of E-0118 calib118.py; only change: --corpus <pt [n,L] token ids> replaces the WikiText-2 draw (no --corpus = identical to calib118)."""
"""E-0118 p1 (2): COPY of E-0109 calib_gga_b.py (= E-0067 calib_gga.py: 32 WikiText-2 train x 2048, seed 0, writeback adjoints, reservoir 64,
Eq. 8 cost) that SAVES the per-head cost matrix instead of planning: widths {2, 4, 6, 8} (STEP fit, as GGA), 16 (fp16 cast = GGA pivot storage,
same Eq. 8 cost of x.half() - x) and 32 (fp32, no rounding: cost 0 exactly). The plan is made offline by plan118.py (byte budget DP).
Writes <out>.pt = {names, H per layer, w (impact factors) per layer, widths, cost [n_heads, 6] float64}."""
import argparse, json, time
import torch
from transformers import AutoModelForCausalLM
import statequant as sq
from statequant.step_quant import fit
from statequant.step_quant import impact_factors

p = argparse.ArgumentParser()
p.add_argument("--model", required=True); p.add_argument("--n", type=int, default=32); p.add_argument("--L", type=int, default=2048)
p.add_argument("--out", required=True); p.add_argument("--corpus", default="")
a = p.parse_args()
from datasets import load_dataset
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(a.model)
if a.corpus:
    calib = torch.load(a.corpus)
else:
    text = "\n\n".join(t for t in load_dataset("wikitext", "wikitext-2-raw-v1", split="train")["text"] if t.strip())
    ids = tok(text, return_tensors="pt").input_ids[0]
    g = torch.Generator().manual_seed(0)
    starts = torch.randint(0, len(ids) - a.L, (a.n,), generator=g)
    calib = torch.stack([ids[s:s + a.L] for s in starts.tolist()])
assert calib.shape == (a.n, a.L), calib.shape
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa").eval()
WIDTHS = [2, 3, 4, 6, 8, 16, 32]
OUT = {}


class GGAc(sq.GGA):
    def finalize(self, device=None):
        device = device or 'cuda'
        names = sorted(self.res); costs = []; ws = {}
        for name in names:
            w = impact_factors(self.omega[name] / self.count[name], self.gamma).to(device)
            d = []
            for b in WIDTHS:
                tot = 0
                for S, G in self.res[name].items:
                    x, Gd = S[None].to(device), G[None].to(device)
                    if b == 32: err = torch.zeros_like(x)
                    else: err = fit(x, torch.full((w.shape[0],), b, dtype=torch.long, device=device), w, self.group) - x
                    tot = tot + (Gd * err).square().sum((0, 2, 3)).double().cpu()
                d.append(tot / (2 * len(self.res[name].items)))
            costs.append(torch.stack(d, -1)); ws[name] = w.cpu()
        OUT.update(names=names, H=[int(ws[n].shape[0]) for n in names], w=ws, widths=WIDTHS, cost=torch.cat(costs), group=self.group)
        self.res, self.omega, self.count = {}, {}, {}


q = GGAc(4)
t0 = time.time()
q.calibrate_model(model, calib)
OUT.update(n_seq=a.n, L=a.L, starts=(starts.tolist() if not a.corpus else None), wall_s=time.time() - t0, peak_mem_GiB=torch.cuda.max_memory_allocated() / 2 ** 30)
torch.save(OUT, a.out)
c = OUT['cost']; print(json.dumps(dict(heads=c.shape[0], wall_s=OUT['wall_s'], mean_cost={b: float(c[:, i].mean()) for i, b in enumerate(WIDTHS)})))
