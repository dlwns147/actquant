"""E-0075 item 1 (split A): per GDN head and menu option, the loss-weighted state-error statistics on fp's own dev traces.

Per item: prompt (E-0064 chat template, thinking) + fp's first W generated tokens, one BF16 forward + backward of the
summed teacher-forced CE of the generated tokens (GGA's Recorder on the op output: g_t = dL/do_t per head), the inputs
(q, k normalised as the kernel, v, beta, decay a) per GDN layer. Then per layer, in fp32, the exact recurrence and the
writeback adjoints G^wb_n (Eq. 6, GGA's code path, every n) and, for all 17 options at once, the per-head isolated
quantized recurrence of the GGA preset (fp prompt, rounded at the prompt end and after every decoded token; Weyl store
index t = 0 at the prompt end; PW: O = Q(S_new - R) + R, R = the last 8 writes, exact). Recorded per [layer, option, head]:
  D      = sum_p g_p . (o~_p - o_p)          first-order loss change of the whole trace (all cross terms)
  xsum   = sum_n <G_n, e_n>                 the same through the adjoint (check: == D)
  within = sum_n <G_n, e_n>^2               within-write (cross-entry terms kept, cross-time dropped)
  diag   = sum_n sum_ij (G_n * e_n)_ij^2    GGA's Eq. 8 form on the same injected errors
  energy = sum_n ||e_n||^2,  esum = sum_n sum_ij e_n,  eabs = sum_n sum_ij |e_n|
  ac[l]  = sum_n <e_n, e_{n-l}>,  xl[l] = sum_n x_n x_{n-l}  for lags LAGS
  diagfp = GGA's own Eq. 8 sum on the EXACT states every 8th n (Q(S_n) - S_n), options 0..7 (no PW)
Writes results/<out>/<idx>.npz."""
import argparse, json, os, time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import items as I
from statequant.patch import _LAYER, _patched
from statequant.schedule import Schedule
from statequant.families import Piece
from statequant.step_quant import _normalised_inputs
import common as C

LAGS = (1, 2, 4, 8, 16, 32, 64)
p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--ids", required=True, help="comma list of GSM8K train idx")
p.add_argument("--W", type=int, default=1024)
p.add_argument("--out", required=True)
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
fp_rows = {json.loads(l)["idx"]: json.loads(l) for l in open(C.FP_ROWS)}
ids = [int(x) for x in a.ids.split(",")]
qtext = {i: q for i, q, _ in I.load("train", ids)}
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda",
                                             attn_implementation="sdpa").eval()
for prm in model.parameters():
    prm.requires_grad_(False)
plan = C.load_plan()
dev = "cuda"
O = len(C.OPTS)
bits = torch.tensor([b for b, r, pw in C.OPTS], device=dev)
weyl = torch.tensor([r == "weyl" for b, r, pw in C.OPTS], device=dev)
pwm = torch.tensor([float(pw) for b, r, pw in C.OPTS], device=dev).view(O, 1, 1, 1)
recs = {}


class Recorder:
    def __init__(self, orig, sch, bnd, pos, fam, op):
        self.orig, self.fam, self.op = orig, fam, op

    def __call__(self, *args, **kw):
        out = self.orig(*args, **kw)
        kw = {**dict(zip(self.op.positional, args)), **kw}
        o = out[0] if isinstance(out, tuple) else out
        o.retain_grad()
        recs[_LAYER.get()] = (kw, o, self.fam)
        return out


def Aop(X, k, beta, a):
    """A X = a (X - beta k (k^T X)) for X [..., H, dk, dv]; k [H, dk], beta, a [H]."""
    kx = torch.einsum("hk,...hkv->...hv", k, X)
    return a[:, None, None] * (X - beta[:, None, None] * k[:, :, None] * kx[..., None, :])


def AopT(X, k, beta, a):                                   # A symmetric in the dk index: A^T = A
    return Aop(X, k, beta, a)


@torch.no_grad()
def sim_layer(q, k, v, beta, a, g, P, Tn, w, ph, orec):
    H, dk, dv = q.shape[1], q.shape[2], v.shape[2]
    S = torch.zeros(H, dk, dv, device=dev)
    for t in range(P):
        S = Aop(S, k[t], beta[t], a[t]) + beta[t][:, None, None] * k[t][:, :, None] * v[t][:, None, :]
    # writeback adjoints G^wb_n, n = P .. Tn-1
    Gs = torch.empty(Tn - P, H, dk, dv, device=dev)
    G = torch.zeros(H, dk, dv, device=dev)
    for t in range(Tn, P, -1):
        if t < Tn:
            Gs[t - P] = G
        J = q[t - 1][:, :, None] * g[t - 1][:, None, :] + G
        G = AopT(J, k[t - 1], beta[t - 1], a[t - 1])
    Gs[0] = G
    N = Tn - P
    z = lambda *s: torch.zeros(*s, device=dev, dtype=torch.float64)
    st = {n: z(O + 1, H) for n in ("D", "xsum", "within", "diag", "energy", "esum", "eabs")}
    ac, xl = z(len(LAGS), O + 1, H), z(len(LAGS), O + 1, H)
    diagfp = z(8, H)
    ring = torch.zeros(65, O + 1, H, dk, dv, device=dev, dtype=torch.bfloat16)
    xs = torch.zeros(N, O + 1, H, device=dev, dtype=torch.float64)

    def quant(X, R, t):
        Qo = C.fit_multi(X[:O] - pwm * R, bits, weyl, w, C.weyl_u_t(ph, t)) + pwm * R
        return torch.cat([Qo, X[O:].half().float()])

    def record(i, G, e):
        Ge = G * e
        x = Ge.sum((-1, -2))
        st["xsum"] += x; st["within"] += x.double() ** 2; st["diag"] += Ge.square().sum((-1, -2)).double()
        st["energy"] += e.square().sum((-1, -2)).double(); st["esum"] += e.sum((-1, -2)).double()
        st["eabs"] += e.abs().sum((-1, -2)).double()
        xs[i] = x.double()
        for j, lg in enumerate(LAGS):
            if i >= lg:
                ac[j] += (e * ring[(i - lg) % 65].float()).sum((-1, -2)).double()
        ring[i % 65] = e.to(torch.bfloat16)

    R = torch.zeros(H, dk, dv, device=dev)
    rd = [0.0, 0.0]
    pairs = []
    St = quant(S.expand(O + 1, H, dk, dv), R, 0)
    record(0, Gs[0], St - S)
    ts = 0
    for pp in range(P, Tn):
        kp, bp, ap = k[pp], beta[pp], a[pp]
        wr = bp[:, None, None] * kp[:, :, None] * v[pp][:, None, :]
        S = Aop(S, kp, bp, ap) + wr
        Sn = Aop(St, kp, bp, ap) + wr
        o_ex = torch.einsum("hkv,hk->hv", S, q[pp])
        rd[0] += float((o_ex - orec[pp]).square().sum()); rd[1] += float(orec[pp].square().sum())
        dO = torch.einsum("ohkv,hk->ohv", Sn - S, q[pp])
        st["D"] += (g[pp] * dO).sum(-1).double()
        n = pp + 1
        if n >= Tn:
            break
        pairs = [(ap[:, None] * (x - bp[:, None] * kp * (kp * x).sum(-1, keepdim=True)), vv) for x, vv in pairs]
        pairs.append((bp[:, None] * kp, v[pp]))
        pairs = pairs[-C.M:]
        R = sum(x[:, :, None] * vv[:, None, :] for x, vv in pairs)
        ts += 1
        St = quant(Sn, R, ts)
        record(n - P, Gs[n - P], St - Sn)
        if n % 8 == 0:
            ef = C.fit_multi(S.expand(8, H, dk, dv), bits[:8], weyl[:8], w, C.weyl_u_t(ph, ts)) - S
            diagfp += (Gs[n - P] * ef).square().sum((-1, -2)).double()
    for j, lg in enumerate(LAGS):
        xl[j] = (xs[lg:] * xs[:-lg]).sum(0) if N > lg else 0
    out = {k_: v_.cpu().numpy() for k_, v_ in st.items()}
    out.update(ac=ac.cpu().numpy(), xl=xl.cpu().numpy(), diagfp=diagfp.cpu().numpy(), N=N,
               readout_relerr=np.array((rd[0] / max(rd[1], 1e-30)) ** 0.5))
    return out


for idx in ids:
    t0 = time.time()
    row = fp_rows[idx]
    prompt = tok.apply_chat_template([{"role": "user", "content": qtext[idx] + C.PROMPT_SUFFIX}], tokenize=False,
                                     add_generation_prompt=True, enable_thinking=True)
    pid = tok(prompt, return_tensors="pt").input_ids[0]
    gen = torch.tensor(row["ids"][: a.W])
    P = len(pid)
    seq = torch.cat([pid, gen])[None].to(dev)
    Tn = seq.shape[1]
    recs.clear()
    emb = model.get_input_embeddings()
    with torch.enable_grad(), _patched(model, Schedule(prefill=1 << 30, decode=1, buffer_bits=0), None,
                                       carry=lambda *z: Recorder(*z)):
        x = emb(seq).detach().requires_grad_(True)
        logits = model(inputs_embeds=x, use_cache=False).logits
        loss = torch.nn.functional.cross_entropy(logits[0, P - 1:-1].float(), seq[0, P:], reduction="sum")
        loss.backward()
    t_fb = time.time() - t0
    res, chk = {}, {}
    for li in sorted(recs):
        kw, o, fam = recs[li]
        pc = Piece(kw, fam, li)
        q, k, lg, beta = _normalised_inputs(pc)
        v = pc.inputs()["v"].float()[0]
        g = o.grad.float()[0]
        q, k, beta, av = q[0].float(), k[0].float(), beta[0].float(), lg[0].float().exp()
        w = plan[li][1].to(dev).float()
        ph = C.weyl_phase(q.shape[1], q.shape[2], v.shape[2], dev)
        # readout check: exact fp32 recurrence vs the op's output on the generated positions
        r = sim_layer(q, k, v, beta, av, g, P, Tn, w, ph, o.detach().float()[0])
        res[li] = r
        chk.setdefault("ro", []).append(float(r["readout_relerr"]))
        chk[li] = float(np.abs(r["D"] - r["xsum"]).max() / max(np.abs(r["D"]).max(), 1e-30))
    lossv = float(loss)
    del logits, x, loss
    recs.clear()
    stack = {kk: np.stack([res[li][kk] for li in sorted(res)]) for kk in res[0] if kk != "N"}
    np.savez_compressed(f"{a.out}/{idx}.npz", P=P, Tn=Tn, N=Tn - P, loss=lossv, **stack)
    print(json.dumps({"idx": idx, "P": P, "N": Tn - P, "fb_s": round(t_fb, 1), "wall_s": round(time.time() - t0, 1),
                      "D_vs_xsum_relmax": max(v_ for k_, v_ in chk.items() if k_ != "ro"),
                      "readout_relerr_max": max(chk["ro"]), "loss": lossv,
                      "peak_GiB": round(torch.cuda.max_memory_allocated() / 2 ** 30, 1)}), flush=True)
print("DONE")
