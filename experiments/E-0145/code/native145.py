"""E-0145 p1: native K3 finite cost C^K1 of the four cells (L1 h25, L12 h6) x (w2, w3), per calibration window.
For each of the 32 windows of draw s (E-0144 starts): K3 forward+backward (kvk3, identity STE) records the fp32 GDN states S_t and writeback adjoints G_t
of layers 1 and 12 (copied from calib144 / gga.py). For NS random snapshot times t and each cell the donor residual eta = fit(S_t, b) - S_t (E-0144 w, group)
is injected into the head's state; its exact linear continuation Dq_tau = (prod a(I - b k k^T) eta)^T q_tau is added to the op readout o of that layer
(tokens tau >= t); the full model is re-run with native K3 reads AND writes (K1: perturbed k, v are re-coded by the deployed kernel). Response
dL = sum_tau CE(perturbed) - CE(zero injection), same K3 forward. Prices per snapshot: OP = 0.5 ||G * eta||^2 (Eq. 8), K1 = 0.5 dL^2, lin = <G, eta>."""
import argparse, json, os, sys, time
p = argparse.ArgumentParser()
p.add_argument("--model", required=True); p.add_argument("--seed", type=int, required=True); p.add_argument("--win", default="0:32")
p.add_argument("--ns", type=int, default=16); p.add_argument("--out", required=True); p.add_argument("--dtype", default="float32")
p.add_argument("--null", action="store_true"); p.add_argument("--rep", type=int, default=0); p.add_argument("--nok3", action="store_true"); p.add_argument("--scan", action="store_true")
a = p.parse_args()
sys.path.append('/SSD/actquant_rloop/E-0128/code125'); os.environ['E111_LSTAR'] = '0'
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3_5 import modeling_qwen3_5 as MQ
from datasets import load_dataset
import importlib
G = importlib.import_module("statequant.methods_ext.gga")
from statequant.patch import _LAYER, _patched
from statequant.families import Piece
from statequant.schedule import Schedule
from statequant.step_quant import fit, _normalised_inputs
import kvk3x as kvk3

CELLS = [(1, 25), (12, 6)]; WIDTHS = [2, 3]; LAYERS = sorted({l for l, _ in CELLS})
cal = torch.load(f'/SSD/actquant_rloop/E-0144/cal/k3_s{a.seed}.pt', weights_only=False)
starts = cal['starts']; WTS = cal['w']; GROUP = cal['group']
w0, w1 = map(int, a.win.split(':'))
dt = getattr(torch, a.dtype); dev = 'cuda'

tok = AutoTokenizer.from_pretrained(a.model)
text = "\n\n".join(t for t in load_dataset("wikitext", "wikitext-2-raw-v1", split="train")["text"] if t.strip())
ids = tok(text, return_tensors="pt").input_ids[0]
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dt, device_map="cuda", attn_implementation="sdpa").eval()
for prm in model.parameters(): prm.requires_grad_(False)
if not a.nok3: kvk3.install(MQ)
emb = model.get_input_embeddings()
MODE = dict(kind='rec'); REC = {}; INJ = {}          # INJ[layer] = (head, delta_o [T, dv])


class Rec:
    def __init__(self, orig, sch, bnd, pos, fam, op):
        self.orig, self.fam, self.op = orig, fam, op

    def __call__(self, *args, **kw):
        out = self.orig(*args, **kw)
        layer = _LAYER.get()
        o = out[0] if isinstance(out, tuple) else out
        if MODE['kind'] == 'rec' and layer in LAYERS:
            kw = {**dict(zip(self.op.positional, args)), **kw}
            o.retain_grad(); REC[layer] = (kw, o, self.fam)
        if MODE['kind'] == 'inj' and layer in INJ:
            h, d = INJ[layer]
            o = o.clone(); o[0, -d.shape[0]:, h, :] += d.to(o.dtype)
            out = (o,) + tuple(out[1:]) if isinstance(out, tuple) else o
        return out


def ce(x, y):
    logits = model(inputs_embeds=x, use_cache=False).logits
    return F.cross_entropy(logits[0, :-1].float(), y[0, 1:], reduction='none')


def tail(Rn, q, k, b, aa, t, T):
    """exact linear continuation of a state error Rn [n, dk, dv] injected after t tokens: o_tau (tau >= t) = (S_tau)^T q_tau -> [n, T - t, dv]."""
    out = []
    for tau in range(t, T):
        kk = k[tau]
        Rn = aa[tau] * (Rn - b[tau] * kk[None, :, None] * torch.einsum('k,nkv->nv', kk, Rn)[:, None, :])
        out.append(torch.einsum('nkv,k->nv', Rn, q[tau]))
    return torch.stack(out, 1)


res = []; t00 = time.time()
gen = torch.Generator()
for wi in range(w0, w1):
    s = starts[wi]; idv = ids[s:s + 2048][None].to(dev); T = idv.shape[1]
    x = emb(idv).detach().requires_grad_(True)
    MODE['kind'] = 'rec'; REC.clear()
    with torch.enable_grad(), _patched(model, Schedule(prefill=1 << 30, decode=1, buffer_bits=0), None, carry=lambda *z: Rec(*z)):
        logits = model(inputs_embeds=x, use_cache=False).logits
        loss = F.cross_entropy(logits[0, :-1].float(), idv[0, 1:], reduction='sum'); loss.backward()
    data = {}
    with torch.no_grad():
        for l in LAYERS:
            kw, o, fam = REC[l]; pc = Piece(kw, fam, l)
            q, k, lg, beta = _normalised_inputs(pc); v = pc.inputs()['v'].float()
            q0, k0, b0, v0 = q[0].float(), k[0].float(), beta[0].float(), v[0]; aa = lg[0].float().exp()
            snaps = G.states_at(q0, k0, v0, b0, aa, 8); adj = G.writeback_adjoints(q0, k0, b0, aa, o.grad.float()[0], 8)
            data[l] = (q0, k0, b0, aa, snaps, adj)
    del logits, loss, x; REC.clear(); torch.cuda.empty_cache()
    gen.manual_seed(100000 * a.rep + 1000 * a.seed + wi)
    times = sorted(torch.randperm(T // 8 - 1, generator=gen)[:a.ns].add(1).mul(8).tolist())      # t in 8..T-8, as the reservoir's grid
    MODE['kind'] = 'inj'
    with torch.no_grad(), _patched(model, Schedule(prefill=1 << 30, decode=1, buffer_bits=0), None, carry=lambda *z: Rec(*z)):
        INJ.clear(); xe = emb(idv); base = ce(xe, idv)
        if a.null:                                                                                # A2 null: zero injection through the injection path
            INJ[1] = (25, torch.zeros(T - 8, 128, device=dev)); nl = ce(xe, idv); INJ.clear()
            res.append(dict(win=wi, null_maxabs=float((nl - base).abs().max()), null_sum=float((nl - base).sum()))); print(res[-1], flush=True); continue
        if a.scan:
            t = 664; l, h = 1, 25; q0, k0, b0, aa, snaps, adj = data[l]; S = snaps[t]; Gm = adj[t][h]
            bits = torch.full((S.shape[0],), 2, dtype=torch.long, device=dev); eta = (fit(S[None], bits, WTS[l].to(dev), GROUP)[0] - S)[h]
            do = tail(eta[None], q0[:, h], k0[:, h], b0[:, h], aa[:, h], t, T)[0]
            for eps in [0, 0, 1e-3, 1e-2, 0.1, 0.3, 1.0, 1.0, 2.0, -1.0]:
                INJ.clear(); INJ[l] = (h, eps * do); c = ce(xe, idv) - base
                print('eps', eps, 'dL %.5g' % float(c.sum()), 'lin %.5g' % (eps * float((Gm * eta).sum())), 'L1 %.4g' % float(c.abs().sum()), flush=True)
            sys.exit()
        rows = []
        for t in times:
            for (l, h) in CELLS:
                q0, k0, b0, aa, snaps, adj = data[l]
                S = snaps[t]; Gm = adj[t][h]; bits_w = []
                etas = []
                for b in WIDTHS:
                    bits = torch.full((S.shape[0],), b, dtype=torch.long, device=dev)
                    etas.append((fit(S[None], bits, WTS[l].to(dev), GROUP)[0] - S)[h])
                eta = torch.stack(etas)                                                           # [2, dk, dv]
                do = tail(eta, q0[:, h], k0[:, h], b0[:, h], aa[:, h], t, T)                      # [2, T - t, dv]
                for bi, b in enumerate(WIDTHS):
                    INJ.clear(); INJ[l] = (h, do[bi])
                    d = float((ce(xe, idv) - base).sum())                                         # sum CE change (positions < t are unaffected)
                    e = eta[bi]
                    rows.append(dict(win=wi, t=t, layer=l, head=h, width=b, dL=d, lin=float((Gm * e).sum()), op=float(0.5 * (Gm * e).square().sum()),
                                     eta2=float(e.square().sum()), do2=float(do[bi].square().sum())))
        INJ.clear()
    res.extend(rows); print(f'win {wi} done {time.time() - t00:.0f}s rows {len(rows)}', flush=True)
torch.save(dict(rows=res, seed=a.seed, starts=starts, args=vars(a)), a.out)
