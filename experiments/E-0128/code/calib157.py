"""E-0128 p57: Eq. 8 (true-label writeback adjoint) vs Fisher pseudo-label costs on the SAME traces / snapshots as calib152.py.
Same model, same seed-0 WikiText-2 sample (32 x 2048), same reservoir (64 snapshots / layer, seed 0, every 8th token), same codec
(statequant.step_quant.fit, impact factors w), widths {2,3,4,6,8}.
Per sequence: one forward; backward of summed CE with (0) the true labels, (1..K) labels y_t ~ q_t sampled from the W4 model's own
next-token distribution (independent draws). For each (snapshot, head, width) store the raw per-snapshot values
  cw  = sum_kv (G e)^2          (coordinate-wise, = Eq. 8 integrand x 2)
  dir = (sum_kv G e)^2          (directional / Fisher quadratic form)
for the true labels (channel 0) and each draw (channels 1..K). Snapshot -> sequence index kept for a trace bootstrap.
usage: python code/calib157.py --model <Qwen3.5-4B> --out p57/calib157.npz [--K 4] [--n 32] [--L 2048]"""
import argparse, json, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import statequant as sq
from statequant.step_quant import fit, impact_factors, row_impact, _normalised_inputs
from statequant.methods_ext.gga import states_at, writeback_adjoints, _Reservoir

p = argparse.ArgumentParser()
p.add_argument("--model", required=True); p.add_argument("--n", type=int, default=32); p.add_argument("--L", type=int, default=2048)
p.add_argument("--K", type=int, default=4); p.add_argument("--corpus", default=""); p.add_argument("--out", required=True); p.add_argument("--seed", type=int, default=1234)
a = p.parse_args()
tok = AutoTokenizer.from_pretrained(a.model)
if a.corpus:
    calib = torch.load(a.corpus); starts = torch.zeros(len(calib), dtype=torch.long)       # ids saved from the calib152 draw (seed 0)
else:
    from datasets import load_dataset
    text = "\n\n".join(t for t in load_dataset("wikitext", "wikitext-2-raw-v1", split="train")["text"] if t.strip())
    ids = tok(text, return_tensors="pt").input_ids[0]
    g0 = torch.Generator().manual_seed(0)                          # identical draw to calib152.py
    starts = torch.randint(0, len(ids) - a.L, (a.n,), generator=g0)
    calib = torch.stack([ids[s:s + a.L] for s in starts.tolist()])
    if a.out.endswith('.npz'): torch.save(calib, a.out[:-4] + '_ids.pt')
assert calib.shape == (a.n, a.L), calib.shape
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa").eval()
WIDTHS = [2, 3, 4, 6, 8]
V = a.K + 1
OUT = {}


class GGAf(sq.GGA):
    def calibrate_model(self, model, input_ids, batch_size=1):
        from statequant.patch import _LAYER, _patched
        from statequant.schedule import Schedule
        recs = {}

        class Recorder:
            def __init__(self, orig, sch, bnd, pos, fam, op):
                self.orig, self.fam, self.op = orig, fam, op

            def __call__(self, *args, **kw):
                out = self.orig(*args, **kw)
                kw = {**dict(zip(self.op.positional, args)), **kw}
                o = out[0] if isinstance(out, tuple) else out
                assert o.requires_grad
                o.retain_grad()
                recs[_LAYER.get()] = (kw, o, self.fam)
                return out

        emb = model.get_input_embeddings(); dev = next(model.parameters()).device
        params = list(model.parameters()); req = [p_.requires_grad for p_ in params]
        for p_ in params: p_.requires_grad_(False)
        rng = torch.Generator(device=dev).manual_seed(a.seed)
        self.seq = 0
        try:
            with torch.enable_grad(), _patched(model, Schedule(prefill=1 << 30, decode=1, buffer_bits=0), None, carry=lambda *a_: Recorder(*a_)):
                for i in range(len(input_ids)):
                    recs.clear()
                    t0 = time.time()
                    idv = input_ids[i:i + 1].to(dev)
                    x = emb(idv).detach().requires_grad_(True)
                    logits = model(inputs_embeds=x, use_cache=False).logits
                    lg = logits[0, :-1].float()
                    labs = [idv[0, 1:]]
                    with torch.no_grad():
                        pr = torch.softmax(lg, -1)
                        for _ in range(a.K): labs.append(torch.multinomial(pr, 1, generator=rng)[:, 0])
                    grads = {l: [] for l in recs}
                    for j, y in enumerate(labs):
                        loss = torch.nn.functional.cross_entropy(lg, y, reduction='sum')
                        loss.backward(retain_graph=(j < len(labs) - 1))
                        for l, (kw, o, fam) in recs.items():
                            grads[l].append(o.grad.detach().float().clone()); o.grad = None
                    self._sequence(recs, grads)
                    self.seq += 1
                    print(f'seq {i} {time.time() - t0:.1f}s', flush=True)
                    del logits, lg, pr, x, grads
        finally:
            for p_, r_ in zip(params, req): p_.requires_grad_(r_)
        self.finalize()
        return self

    @torch.no_grad()
    def _sequence(self, recs, grads):
        from statequant.families import Piece
        for layer in sorted(recs):
            kw, o, fam = recs[layer]
            pc = Piece(kw, fam, layer)
            q, k, lg, beta = _normalised_inputs(pc)
            v = pc.inputs()['v'].float()
            om = row_impact(q[0], k[0], lg[0], beta[0]).double().sum(0).cpu()
            self.omega[layer] = self.omega.get(layer, 0) + om
            self.count[layer] = self.count.get(layer, 0) + q.shape[1]
            a_ = lg[0].float().exp()
            q0, k0, b0, v0 = q[0].float(), k[0].float(), beta[0].float(), v[0]
            g = torch.cat([gg[0] for gg in grads[layer]], 1)           # [T, V*H, dv]
            H = q0.shape[1]
            rep = lambda t: torch.cat([t] * V, 1)
            snaps = states_at(q0, k0, v0, b0, a_, self.sample_every)
            adj = writeback_adjoints(rep(q0), rep(k0), rep(b0), rep(a_), g, self.sample_every)
            r = self.res.setdefault(layer, _Reservoir(self.max_snapshots))
            for t in sorted(snaps):
                r.offer(lambda t=t: (snaps[t].cpu(), adj[t].view(V, H, *adj[t].shape[1:]).cpu(), self.seq))

    def finalize(self, device='cuda'):
        names = sorted(self.res); costs, seqs, Hs = [], [], []
        for name in names:
            w = impact_factors(self.omega[name] / self.count[name], self.gamma).to(device)
            items = self.res[name].items; H = w.shape[0]
            c = torch.zeros(len(items), H, len(WIDTHS), V, 2, dtype=torch.float64)
            for si, (S, G, sq_i) in enumerate(items):
                x, Gd = S[None].to(device), G.to(device)                # [1,H,dk,dv], [V,H,dk,dv]
                for wi, b in enumerate(WIDTHS):
                    e = (fit(x, torch.full((H,), b, dtype=torch.long, device=device), w, self.group) - x)[0]   # [H,dk,dv]
                    c[si, :, wi, :, 0] = (Gd * e).square().sum((2, 3)).double().cpu().T
                    c[si, :, wi, :, 1] = (Gd * e).sum((2, 3)).square().double().cpu().T
            costs.append(c); seqs.append(torch.tensor([it[2] for it in items])); Hs.append(H)
        OUT.update(names=names, H=Hs, cost=torch.stack(costs), seq=torch.stack(seqs))
        self.res, self.omega, self.count = {}, {}, {}


q = GGAf(4)
t0 = time.time()
q.calibrate_model(model, calib)
import numpy as np
np.savez(a.out, cost=OUT['cost'].numpy(), seq=OUT['seq'].numpy(), widths=np.array(WIDTHS), H=np.array(OUT['H']), names=np.array(OUT['names']),
         starts=np.array(starts.tolist()), K=a.K, n_seq=a.n, L=a.L, wall_s=time.time() - t0)
c = OUT['cost']
print(json.dumps(dict(shape=list(c.shape), wall_s=time.time() - t0, mean_true_cw=c[..., 0, 0].mean().item(), mean_pseudo_cw=c[..., 1:, 0].mean().item(),
                      mean_true_dir=c[..., 0, 1].mean().item(), mean_pseudo_dir=c[..., 1:, 1].mean().item())))
