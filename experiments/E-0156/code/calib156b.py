"""E-0156 p1 stage 1: STEPQuant calibration (StateQuant 71d6db6 step_quant.py, same trace / fit / lifetime code) that also dumps the per-head price matrices.
Deviation from the repo default, listed: pivots=32 (GGA paper's 'STEP@4+PW' 5.790 b/value matches 32 fp16 pivots; the repo default scales 32 of 2304 heads to 11 of 768).
Outputs: results/stepprice.npz: cost[768,C] = d_u(b) * L_u (STEP price), d[768,C] (omega-weighted error), raw[768,C] (unweighted error energy of the same fit), L[768], meanlogdecay[768], cands;
         results/plan_STEP4p32.pt (StepQuant.save format), plan_STEP4p11.pt (repo default pivots, recomputed from the same cost, must equal calib156 plan_STEP4.pt).
usage: python calib156b.py --model M --out DIR"""
import argparse, json, time
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import statequant as sq
from statequant import step_quant as SQ
p = argparse.ArgumentParser(); p.add_argument("--model", required=True); p.add_argument("--out", required=True)
p.add_argument("--n", type=int, default=32); p.add_argument("--L", type=int, default=2048); a = p.parse_args()
from datasets import load_dataset
tok = AutoTokenizer.from_pretrained(a.model)
text = "\n\n".join(t for t in load_dataset("wikitext", "wikitext-2-raw-v1", split="train")["text"] if t.strip())
ids = tok(text, return_tensors="pt").input_ids[0]
g = torch.Generator().manual_seed(0); starts = torch.randint(0, len(ids) - a.L, (a.n,), generator=g)
calib = torch.stack([ids[s:s + a.L] for s in starts.tolist()])
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa").eval()
DUMP = {}
class Dump(SQ.StepQuant):
    def finalize(self, device='cpu'):
        names = sorted(self.traces); costs, ds, raws, Ls, lds = [], [], [], [], []
        for name in names:
            tr = self.traces[name]
            w = SQ.impact_factors(tr.omega / tr.count, self.gamma).to(device)
            ld = (tr.log_decay / tr.count); L = SQ.lifetime(ld, self.horizon)
            wsq = w[None, :, :, None].square(); d, r = [], []
            for b in self.candidates:
                bits = torch.full((w.shape[0],), b, dtype=torch.long, device=device); tot = 0; rt = 0
                for s in tr.snapshots:
                    x = s[None].to(device); err = (SQ.fit(x, bits, w, self.group) - x).square()
                    tot = tot + (err * wsq).mean((0, 2, 3)).cpu().double(); rt = rt + err.mean((0, 2, 3)).cpu().double()
                d.append(tot / len(tr.snapshots)); r.append(rt / len(tr.snapshots))
            d = torch.stack(d, -1); r = torch.stack(r, -1)
            ds.append(d); raws.append(r); Ls.append(L); lds.append(ld.double()); costs.append(d * L[:, None])
        cost = torch.cat(costs); DUMP.update(cost=cost.numpy(), d=torch.cat(ds).numpy(), raw=torch.cat(raws).numpy(), L=torch.cat(Ls).numpy(), ld=torch.cat(lds).numpy(), cands=np.array(self.candidates), names=np.array(names))
        n = len(cost)
        def build(piv):
            first = SQ.allocate_dp(cost, self.candidates, self.bits * n)
            risk = cost.gather(1, torch.searchsorted(torch.tensor(self.candidates), first)[:, None]).flatten()
            pm = torch.zeros(n, dtype=torch.bool); pm[torch.argsort(risk, descending=True, stable=True)[:piv]] = True
            assign = torch.full((n,), 16, dtype=torch.long); assign[~pm] = SQ.allocate_dp(cost[~pm], self.candidates, self.bits * n - 8 * piv); return assign
        DUMP['assign11'] = build(round(n * 32 / 2304)).numpy(); DUMP['assign32'] = build(32).numpy()
        self.n_pivots = 32
        off = 0
        for name in names:
            w = SQ.impact_factors(self.traces[name].omega / self.traces[name].count, self.gamma); h = w.shape[0]
            self.plan[name] = (torch.from_numpy(DUMP['assign32'][off:off + h]).clone(), w.cpu()); self.masks[name] = self.plan[name][0] == 16; off += h
        self.traces, self._dev = {}, {}
q = Dump(4, pivots=32)
t0 = time.time(); q = sq.calibrate(model, q, calib, period=8) or q
q.save(a.out + "/plan_STEP4p32.pt")
np.savez(a.out + "/stepprice.npz", **DUMP)
print(json.dumps({"wall_s": time.time() - t0, "hist32": {int(b): int((DUMP['assign32'] == b).sum()) for b in np.unique(DUMP['assign32'])}, "hist11": {int(b): int((DUMP['assign11'] == b).sum()) for b in np.unique(DUMP['assign11'])}}))
