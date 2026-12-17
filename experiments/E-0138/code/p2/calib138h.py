"""E-0138 p1 calibration harness (COPY-with-changes of E-0128 calib152.py = E-0118 calib118.py + width 3; gs15 aqrl_main, StateQuant GGA).
Same estimator as calib152 (writeback adjoint G^wb of summed CE, fp32 recurrences, STEP fit, reservoir of (S_t, G_t) pairs every 8th token,
Eq. 8 cost 1/(2N) sum ||G (.) (Q_b(S)-S)||^2, widths 2,3,4,6,8,16,32). Changes:
  --mode wt2     : the calib152 data draw (32 x 2048 WikiText-2 train, seed 0)  -> arm A (reproduction) and tau_h for arm B
  --mode traces  : the DeepScaleR reference traces (prompt + generated ids, full length, loss on generated tokens only) -> arm C
  --loss ce      : summed next-token CE (Eq. 6/8).   --loss k2 : K2 score-function loss  L = sum_s (C - m_s) log pi0(a_s|x_s)
                   (pi0 = temp 1, top-k 20, top-p 0.95 renormalised; m_s out-of-fold cap rate among other traces alive at s);
                   for k2 the saved quantity is the SIGNED contraction  sum_t <G_t, Delta_{b,t}>  (linear, no square), mean over snapshots.
  Memory: the loss is computed from the last hidden state in 2048-position chunks (checkpointed lm_head + CE) so that 16K traces fit; the
  adjoint recurrence runs over the whole trace carrying G^wb across all steps (no shorter window).
  Saves per head: cost [n,7] (all reservoir items), cost_a / cost_b (items of even / odd trace index = split halves), cost64 (random 64-item
  subset), tau (memory length of arXiv:2612.12939 Eq. 3), mean_logdecay, n_items. Also per-snapshot position bins if --bins.
usage: python calib138.py --model <Qwen3.5-4B> --mode wt2|traces --out x.pt [--traces c24_traces.json --items c24_items.json --ntr 24 --loss ce|k2 --reservoir 256]"""
import argparse, json, time
import torch, torch.utils.checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer
import statequant as sq
from statequant.step_quant import fit, impact_factors, _normalised_inputs, row_impact
from statequant.methods_ext.gga import _Reservoir, states_at, writeback_adjoints

p = argparse.ArgumentParser()
p.add_argument("--model", required=True); p.add_argument("--out", required=True)
p.add_argument("--mode", default="wt2"); p.add_argument("--n", type=int, default=32); p.add_argument("--L", type=int, default=2048)
p.add_argument("--traces", default=""); p.add_argument("--items", default=""); p.add_argument("--ntr", type=int, default=24)
p.add_argument("--loss", default="ce"); p.add_argument("--reservoir", type=int, default=64)
p.add_argument("--horizon", type=int, default=0); p.add_argument("--ncut", type=int, default=10); p.add_argument("--fullfwd", type=int, default=0)
p.add_argument("--ckpt", type=int, default=1); p.add_argument("--chunk", type=int, default=2048); p.add_argument("--max-len", type=int, default=0)
a = p.parse_args()
tok = AutoTokenizer.from_pretrained(a.model)
SEQ = []          # list of dict(ids [T] long, n_in int, capped bool)
if a.mode == "wt2":
    from datasets import load_dataset
    text = "\n\n".join(t for t in load_dataset("wikitext", "wikitext-2-raw-v1", split="train")["text"] if t.strip())
    ids = tok(text, return_tensors="pt").input_ids[0]
    g = torch.Generator().manual_seed(0)
    starts = torch.randint(0, len(ids) - a.L, (a.n,), generator=g)
    for s in starts.tolist(): SEQ.append(dict(ids=ids[s:s + a.L], n_in=0, capped=False, id=f"wt2@{s}"))
else:
    TR = json.load(open(a.traces)); IT = {x["id"]: x for x in json.load(open(a.items))}
    for t in TR[:a.ntr]:
        pr = tok(tok.apply_chat_template([{"role": "user", "content": IT[t["id"]]["user"]}], tokenize=False, add_generation_prompt=True, enable_thinking=True),
                 add_special_tokens=False).input_ids
        assert len(pr) == t["n_in"], (t["id"], len(pr), t["n_in"])
        gi = t["gen_ids"][:a.max_len] if a.max_len else t["gen_ids"]
        SEQ.append(dict(ids=torch.tensor(pr + gi), n_in=len(pr), capped=t["finish"] != "stop", id=t["id"]))
print("sequences", len(SEQ), "tokens", sum(len(s["ids"]) for s in SEQ), "capped", sum(s["capped"] for s in SEQ), flush=True)

# K2: out-of-fold cap rate m_s per trace and generated position s (others alive at s, i.e. generated length > s or capped)
if a.loss == "k2":
    Lg = [len(s["ids"]) - s["n_in"] for s in SEQ]; Cc = [int(s["capped"]) for s in SEQ]
    overall = lambda i: sum(c for j, c in enumerate(Cc) if j != i) / max(1, len(Cc) - 1)
    for i, s in enumerate(SEQ):
        T = Lg[i]; num = torch.zeros(T); den = torch.zeros(T)
        for j in range(len(SEQ)):
            if j == i: continue
            lj = Lg[j]; num[:min(lj, T)] += Cc[j]; den[:min(lj, T)] += 1
            # a capped trace stays alive (cap = right-censored at its length); stopped traces leave the risk set at their length
        s["m"] = torch.where(den > 0, num / den.clamp(min=1), torch.full((T,), overall(i)))
        s["C"] = Cc[i]

model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa").eval()
if a.ckpt:                                   # per-decoder-layer activation checkpointing (training-mode flag only; no dropout in this model)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.train()
WIDTHS = [2, 3, 4, 6, 8, 16, 32]
REC = [True]
OUT = {}
dev = "cuda"


def k2_mask(lg):
    """top-k 20 then top-p 0.95 (vLLM order), temperature 1: boolean keep mask [n, V] from logits (no grad)."""
    v, ix = lg.float().topk(20, -1)
    pr = torch.softmax(v, -1); cs = pr.cumsum(-1)
    keep = (cs - pr) < 0.95
    # (vLLM top-p applied after top-k on the renormalised top-k distribution)
    m = torch.zeros_like(lg, dtype=torch.bool); m.scatter_(-1, ix, keep)
    return m


def chunk_loss(h, lm_head, tgt, kind, m=None):
    lg = lm_head(h).float()
    if kind == "ce":
        return torch.nn.functional.cross_entropy(lg, tgt, reduction="sum")
    with torch.no_grad(): keep = k2_mask(lg)
    lg = lg.masked_fill(~keep, float("-inf"))
    lp = torch.log_softmax(lg, -1).gather(-1, tgt[:, None])[:, 0]
    lp = torch.where(torch.isfinite(lp), lp, torch.zeros_like(lp))          # a sampled token outside the replay nucleus: weight 0
    return (m * lp).sum()


class GGAc(sq.GGA):
    def __init__(self, *aa, **kw):
        super().__init__(*aa, **kw)
        self.ld, self.ldn, self.tau_cnt = {}, {}, {}
        self.cur = 0; self.fin_stats = []

    def calibrate_model(self, model, seqs, batch_size=1):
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
                assert o.requires_grad, 'GGA calibration: the op output has no autograd graph'
                if REC[0]:                                   # only the first (original-graph) forward; the checkpoint recompute during backward is not recorded
                    o.retain_grad(); recs[_LAYER.get()] = (kw, o, self.fam)
                return out

        emb = model.get_input_embeddings()
        params = [q_ for q_ in model.parameters()]; req = [q_.requires_grad for q_ in params]
        for q_ in params: q_.requires_grad_(False)
        try:
            with torch.enable_grad(), _patched(model, Schedule(prefill=1 << 30, decode=1, buffer_bits=0), None, carry=lambda *aa: Recorder(*aa)):
                for i, sq_ in enumerate(seqs):
                    Ttot = len(sq_["ids"]); n_in = sq_["n_in"]; H = a.horizon
                    g_ = torch.Generator().manual_seed(1000 + i)
                    # horizon mode: ncut write positions t0 (generated region, multiples of sample_every); per t0 one adjoint of the loss window (t0, min(t0+H, end)]
                    t0s = sorted(set(int(x) // 8 * 8 for x in torch.randint(n_in, Ttot - 2, (a.ncut,), generator=g_).tolist()))
                    for t0 in t0s:
                        t_ = time.time(); recs.clear(); self.cur = i
                        c = min(t0 + H, Ttot - 1)                    # last target index inside the window
                        ids = sq_["ids"][None, :(Ttot if a.fullfwd else c + 1)].to(dev)
                        x = emb(ids).detach().requires_grad_(True)
                        REC[0] = True
                        hid = model.model(inputs_embeds=x, use_cache=False).last_hidden_state[0]
                        tot = 0.
                        for c0 in range(t0, c, a.chunk):             # position p predicts token p+1; window targets t0+1 .. c
                            c1 = min(c0 + a.chunk, c)
                            tgt = ids[0, c0 + 1:c1 + 1]
                            tot = tot + torch.utils.checkpoint.checkpoint(chunk_loss, hid[c0:c1], model.lm_head, tgt, a.loss, None, use_reentrant=False)
                        REC[0] = False
                        tot.backward()
                        self.fin_stats.append(dict(id=sq_["id"], t0=t0, c=c, loss=float(tot)))
                        self.only = t0
                        self._sequence(recs)
                        del hid, tot, x
                        print(f"seq {i} {sq_['id']} t0={t0} c={c} T={Ttot} loss={self.fin_stats[-1]['loss']:.4g} {time.time() - t_:.0f}s peak={torch.cuda.max_memory_allocated() / 2**30:.1f}G", flush=True)
        finally:
            for q_, r_ in zip(params, req): q_.requires_grad_(r_)
        self.finalize()
        return self

    @torch.no_grad()
    def _sequence(self, recs):
        from statequant.families import Piece
        for layer in sorted(recs):
            kw, o, fam = recs[layer]
            pc = Piece(kw, fam, layer)
            q, k, lg, beta = _normalised_inputs(pc)
            v = pc.inputs()['v'].float(); g = o.grad.float()
            om = row_impact(q[0], k[0], lg[0], beta[0]).double().sum(0).cpu()
            self.omega[layer] = self.omega.get(layer, 0) + om
            self.count[layer] = self.count.get(layer, 0) + q.shape[1]
            self.ld[layer] = self.ld.get(layer, 0) + lg[0].double().sum(0).cpu(); self.ldn[layer] = self.ldn.get(layer, 0) + lg.shape[1]
            aa = lg[0].float().exp()
            q0, k0, b0, v0, g0 = q[0].float(), k[0].float(), beta[0].float(), v[0], g[0]
            snaps = states_at(q0, k0, v0, b0, aa, self.sample_every)
            adj = writeback_adjoints(q0, k0, b0, aa, g0, self.sample_every)
            r = self.res.setdefault(layer, _Reservoir(self.max_snapshots))
            tr = self.cur
            kt = min(snaps, key=lambda u: abs(u - self.only))      # the snapshot at the write position t0
            for t in [kt]:
                r.offer(lambda t=t: (snaps[t].cpu(), adj[t].cpu(), tr, t))
            del snaps, adj
        for layer in list(recs): recs[layer] = None

    def finalize(self, device=None):
        device = 'cuda'
        names = sorted(self.res); costs, extra = [], dict(a=[], b=[], s64=[], pos=[]); ws = {}; taus = []; mld = []; nit = []
        gen = torch.Generator().manual_seed(1)
        for name in names:
            w = impact_factors(self.omega[name] / self.count[name], self.gamma).to(device)
            items = self.res[name].items; n_it = len(items)
            perm = torch.randperm(n_it, generator=gen)[:64].tolist(); s64 = set(perm)
            H = w.shape[0]; d = {k_: [] for k_ in ("all", "a", "b", "s64")}
            for b in WIDTHS:
                acc = {k_: torch.zeros(H, dtype=torch.float64) for k_ in d}; cnt = {k_: 0 for k_ in d}
                for ii, (S, G, tr, t) in enumerate(items):
                    x, Gd = S[None].to(device), G[None].to(device)
                    err = torch.zeros_like(x) if b == 32 else fit(x, torch.full((H,), b, dtype=torch.long, device=device), w, self.group) - x
                    if a.loss == "ce": val = (Gd * err).square().sum((0, 2, 3)).double().cpu()
                    else: val = (Gd * err).sum((0, 2, 3)).double().cpu()                      # signed linear contraction
                    keys = ["all", "a" if tr % 2 == 0 else "b"] + (["s64"] if ii in s64 else [])
                    for k_ in keys: acc[k_] += val; cnt[k_] += 1
                scale = (lambda c: 1 / (2 * max(c, 1))) if a.loss == "ce" else (lambda c: 1 / max(c, 1))
                for k_ in d: d[k_].append(acc[k_] * scale(cnt[k_]))
            costs.append(torch.stack(d["all"], -1)); extra["a"].append(torch.stack(d["a"], -1)); extra["b"].append(torch.stack(d["b"], -1)); extra["s64"].append(torch.stack(d["s64"], -1))
            ws[name] = w.cpu(); mld.append(self.ld[name] / self.ldn[name])
            abar = torch.exp(mld[-1]); taus.append(1 / (1 - abar)); nit.append(n_it)
            extra["pos"].append(torch.tensor([it[3] for it in items]))
            print("final", name, n_it, flush=True)
        OUT.update(names=names, H=[int(ws[n].shape[0]) for n in names], w=ws, widths=WIDTHS, cost=torch.cat(costs), cost_a=torch.cat(extra["a"]), cost_b=torch.cat(extra["b"]),
                   cost64=torch.cat(extra["s64"]), tau=torch.cat(taus), mean_logdecay=torch.cat(mld), n_items=nit, pos=extra["pos"], group=self.group, loss=a.loss, mode=a.mode)
        self.res, self.omega, self.count = {}, {}, {}


q = GGAc(4, max_snapshots=a.reservoir)
t0 = time.time()
q.calibrate_model(model, SEQ)
OUT.update(ids=[s["id"] for s in SEQ], n_tok=[len(s["ids"]) for s in SEQ], wall_s=time.time() - t0, peak_mem_GiB=torch.cuda.max_memory_allocated() / 2 ** 30, seq_stats=q.fin_stats)
torch.save(OUT, a.out)
c = OUT['cost']; print(json.dumps(dict(heads=c.shape[0], wall_s=OUT['wall_s'], mean_cost={b: float(c[:, i].mean()) for i, b in enumerate(WIDTHS)}, tau_med=float(OUT['tau'].median()))))
