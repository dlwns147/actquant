"""E-0144 p1: Eq. 8 head state costs (COPY of E-0128/code/calib152.py: 32 WikiText-2 train x 2048, BF16 Qwen3.5-4B, widths {2,3,4,6,8,16,32}) with
--arm clean | k3 | pw and --seed (window draw; 0 = calib152's). The GGA calibrate_model body is copied from StateQuant methods_ext/gga.py.
  clean : unchanged (P52DB7 protocol).
  k3    : attention runs at the deployed K3 KV operating point: q, k, v Hadamard-rotated (vllm111), query p reads keys j < 128 * ((p - 128) // 128)
          as coded by the decode kernel vllm121._kvq_mix (qmax 7), later keys as bf16; output rotated back. Backward: identity STE through the coder.
  pw    : clean KV; the GDN readout follows PW-S8 (GGA App. B.3: old state fp32, last 8 writes as FP8 E4M3 (p, v), p re-encoded per step; identity
          STE), snapshots are the historical old state O_t (writeback state), adjoint from the gradient on that trajectory."""
import argparse, json, os, sys, time
p = argparse.ArgumentParser()
p.add_argument("--model", required=True); p.add_argument("--arm", required=True, choices=["clean", "k3", "pw"]); p.add_argument("--seed", type=int, default=0)
p.add_argument("--n", type=int, default=32); p.add_argument("--L", type=int, default=2048); p.add_argument("--out", required=True)
a = p.parse_args()
sys.path.append('/SSD/actquant_rloop/E-0128/code125'); os.environ['E111_LSTAR'] = '0'
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3_5 import modeling_qwen3_5 as MQ
from datasets import load_dataset
import statequant as sq
from statequant.step_quant import fit, impact_factors, row_impact, _normalised_inputs
import importlib
G = importlib.import_module("statequant.methods_ext.gga")
from statequant.patch import _LAYER, _patched
from statequant.families import Piece
from statequant.schedule import Schedule
import kvk3

WIDTHS = [2, 3, 4, 6, 8, 16, 32]
OUT = {}
PWCHK = dict(exact_vs_model=0.0, fp32_logical=0.0, pw_delta_rel=[], n=0)


@torch.no_grad()
def pw_sim(q, k, v, beta, a_, every, m=8, enc=G.fp8_vec):
    """q, k [T,H,dk], v [T,H,dv], beta, a_ [T,H]. -> (o_pw - o_exact [T,H,dv], o_exact [T,H,dv], {t: O_t}, final logical state - exact state).
    Ring buffer: slot i of P / V holds the write of token t = i mod m."""
    T, H, dk = k.shape; dv = v.shape[-1]; dev = k.device
    S = torch.zeros(H, dk, dv, device=dev); O = torch.zeros_like(S)
    P = torch.zeros(m, H, dk, device=dev); V = torch.zeros(m, H, dv, device=dev)
    delta = torch.zeros(T, H, dv, device=dev); oex = torch.zeros(T, H, dv, device=dev); snaps = {}
    for t in range(T):
        at, bt, kt, qt, vt = a_[t], beta[t], k[t], q[t], v[t]
        A = lambda X: at[:, None, None] * (X - bt[:, None, None] * kt[:, :, None] * torch.bmm(kt[:, None, :], X))
        S = A(S) + (bt[:, None] * kt)[:, :, None] * vt[:, None, :]
        P = enc(at[None, :, None] * (P - bt[None, :, None] * kt[None] * (kt[None] * P).sum(-1, keepdim=True)))       # R(A p); empty slots stay 0
        O = A(O)
        L = O + torch.einsum('mhk,mhv->hkv', P, V) + (bt[:, None] * kt)[:, :, None] * vt[:, None, :]
        oex[t] = torch.einsum('hkv,hk->hv', S, qt)
        delta[t] = torch.einsum('hkv,hk->hv', L, qt) - oex[t]
        i = t % m
        if t >= m:
            O = O + P[i][:, :, None] * V[i][:, None, :]                                    # merge the oldest pair
        P[i] = enc(bt[:, None] * kt); V[i] = enc(vt)
        if (t + 1) % every == 0:
            snaps[t + 1] = O.clone()
    return delta, oex, snaps, (O + torch.einsum('mhk,mhv->hkv', P, V), S)


class GGAc(G.GGA):
    def calibrate_model(self, model, input_ids, batch_size=1):
        recs = {}; every = self.sample_every

        class Recorder:
            def __init__(self, orig, sch, bnd, pos, fam, op):
                self.orig, self.fam, self.op = orig, fam, op

            def __call__(self, *args, **kw):
                out = self.orig(*args, **kw)
                kw = {**dict(zip(self.op.positional, args)), **kw}
                o = out[0] if isinstance(out, tuple) else out
                assert o.requires_grad, 'GGA calibration: the op output has no autograd graph'
                layer = _LAYER.get(); snaps = None
                if a.arm == 'pw':
                    with torch.no_grad():
                        pc = Piece(kw, self.fam, layer)
                        q, k, lg, beta = _normalised_inputs(pc); v = pc.inputs()['v'].float()
                        delta, oex, snaps, (Sl, S) = pw_sim(q[0].float(), k[0].float(), v[0], beta[0].float(), lg[0].float().exp(), every)
                        rel = lambda x, y: float((x - y).norm() / y.norm())
                        PWCHK['n'] += 1
                        if PWCHK['n'] <= 24:                                                     # setup: my exact recurrence = the op's readout
                            PWCHK['exact_vs_model'] = max(PWCHK['exact_vs_model'], rel(oex, o[0].float()))
                        if PWCHK['n'] == 1:                                                      # setup: with fp32 queue PW = exact
                            d2, *_ = pw_sim(q[0].float(), k[0].float(), v[0], beta[0].float(), lg[0].float().exp(), every, enc=lambda x: x)
                            PWCHK['fp32_logical'] = float(d2.norm() / oex.norm())
                        PWCHK['pw_delta_rel'].append(float(delta.norm() / oex.norm()))
                    o = o + delta[None].to(o.dtype)
                    out = (o,) + tuple(out[1:]) if isinstance(out, tuple) else o
                    snaps = {t: s.cpu() for t, s in snaps.items()}
                o.retain_grad()
                recs[layer] = (kw, o, self.fam, snaps)
                return out

        emb = model.get_input_embeddings(); dev = next(model.parameters()).device
        for prm in model.parameters():
            prm.requires_grad_(False)
        t0 = time.time()
        with torch.enable_grad(), _patched(model, Schedule(prefill=1 << 30, decode=1, buffer_bits=0), None, carry=lambda *x: Recorder(*x)):
            for i in range(len(input_ids)):
                recs.clear()
                ids = input_ids[i:i + 1].to(dev)
                x = emb(ids).detach().requires_grad_(True)
                logits = model(inputs_embeds=x, use_cache=False).logits
                loss = F.cross_entropy(logits[0, :-1].float(), ids[0, 1:], reduction='sum')
                OUT.setdefault('loss', []).append(float(loss) / (ids.shape[1] - 1))
                loss.backward()
                self._seq(recs)
                del logits, loss, x
                print(f'seq {i} nll {OUT["loss"][-1]:.4f} t {time.time() - t0:.0f}s', flush=True)
        self.finalize()
        return self

    @torch.no_grad()
    def _seq(self, recs):
        for layer in sorted(recs):
            kw, o, fam, snaps = recs[layer]
            pc = Piece(kw, fam, layer)
            assert fam.rule == 'delta'
            q, k, lg, beta = _normalised_inputs(pc)
            v = pc.inputs()['v'].float()
            g = o.grad.float()
            om = row_impact(q[0], k[0], lg[0], beta[0]).double().sum(0).cpu()
            self.omega[layer] = self.omega.get(layer, 0) + om
            self.count[layer] = self.count.get(layer, 0) + q.shape[1]
            aa = lg[0].float().exp()
            q0, k0, b0, v0, g0 = q[0].float(), k[0].float(), beta[0].float(), v[0], g[0]
            if snaps is None:
                snaps = G.states_at(q0, k0, v0, b0, aa, self.sample_every)
            adj = G.writeback_adjoints(q0, k0, b0, aa, g0, self.sample_every)
            r = self.res.setdefault(layer, G._Reservoir(self.max_snapshots))
            for t in sorted(snaps):
                r.offer(lambda t=t: (snaps[t].cpu(), adj[t].cpu()))

    def finalize(self, device=None):
        device = device or 'cuda'
        names = sorted(self.res); costs = []; ws = {}
        for name in names:
            w = impact_factors(self.omega[name] / self.count[name], self.gamma).to(device)
            d = []
            for b in WIDTHS:
                tot = 0
                for S, Gd_ in self.res[name].items:
                    x, Gd = S[None].to(device), Gd_[None].to(device)
                    if b == 32: err = torch.zeros_like(x)
                    else: err = fit(x, torch.full((w.shape[0],), b, dtype=torch.long, device=device), w, self.group) - x
                    tot = tot + (Gd * err).square().sum((0, 2, 3)).double().cpu()
                d.append(tot / (2 * len(self.res[name].items)))
            costs.append(torch.stack(d, -1)); ws[name] = w.cpu()
        OUT.update(names=names, H=[int(ws[n].shape[0]) for n in names], w=ws, widths=WIDTHS, cost=torch.cat(costs), group=self.group)


tok = AutoTokenizer.from_pretrained(a.model)
text = "\n\n".join(t for t in load_dataset("wikitext", "wikitext-2-raw-v1", split="train")["text"] if t.strip())
ids = tok(text, return_tensors="pt").input_ids[0]
gen = torch.Generator().manual_seed(a.seed)
starts = torch.randint(0, len(ids) - a.L, (a.n,), generator=gen)
calib = torch.stack([ids[s:s + a.L] for s in starts.tolist()])
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa").eval()
if a.arm == 'k3':
    kvk3.install(MQ)
q = GGAc(4)
t0 = time.time()
q.calibrate_model(model, calib)
if a.arm == 'k3':
    n_attn = len(kvk3.STATS['layers']); assert n_attn == 8, n_attn
    OUT['kv'] = {k: (sorted(v) if isinstance(v, set) else v) for k, v in kvk3.STATS.items()}
if a.arm == 'pw':
    d = PWCHK.pop('pw_delta_rel'); PWCHK['pw_delta_rel_mean'] = sum(d) / len(d); OUT['pwchk'] = PWCHK
OUT.update(arm=a.arm, seed=a.seed, n_seq=a.n, L=a.L, starts=starts.tolist(), wall_s=time.time() - t0, peak_mem_GiB=torch.cuda.max_memory_allocated() / 2 ** 30)
torch.save(OUT, a.out)
c = OUT['cost']
print(json.dumps(dict(arm=a.arm, seed=a.seed, heads=c.shape[0], wall_s=OUT['wall_s'], nll=sum(OUT['loss']) / len(OUT['loss']), peak=OUT['peak_mem_GiB'],
                      pwchk=OUT.get('pwchk'), kv=OUT.get('kv'), mean_cost={b: float(c[:, i].mean()) for i, b in enumerate(WIDTHS)})))
