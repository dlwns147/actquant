"""E-0080 item 1. 8 GSM8K TRAIN prompts of equal token length (no padding), E-0068's calls (one prefill call, then 1-token calls),
512 greedy steps. Per arm (KV x state), W4:
  sdpa        E-0068's fake path (dense DynamicCache, HF sdpa, e61.Sess61 / statequant.apply)   -> its greedy tokens = the script
  f32         the same dense fake cache, decode attention in fp32 (isolates attention arithmetic)
  packed_deq  packed storage (W4 codes, KV pages, packed state), dequantized, the same fp32 attention: must equal f32 bit for bit
  packed      packed storage read by the kernels
Teacher-forced on the sdpa tokens: per-step max |logit diff| and argmax agreement. Free-running: packed vs sdpa first divergence.
Every argmax flip is written with the sdpa top-1/top-2 margin and the local logit difference."""
import argparse, collections, contextlib, json, os, time
import torch
import packed80 as P
import arms68 as R
import arms as A
import statequant as sq
from e61 import Sess61
ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=512); ap.add_argument("--kv", default="16,4,2,prog")
ap.add_argument("--states", default="fp32,s8ef,pace48"); ap.add_argument("--out", required=True); ap.add_argument("--bs", type=int, default=8)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
torch.set_grad_enabled(False)
model, tok = R.load_model(os.environ["M4B"])
fake_w, _ = R.load_model(os.environ["M4B"])
n = P.load_w4(fake_w, os.environ["W4P"], packed=False)
P.load_w4(model, os.environ["W4P"], packed=True)
wneq = sum(int((m.dense() != fake_w.get_submodule(k).weight).sum()) for k, m in model.named_modules() if isinstance(m, P.PackedLinear))
pace, _ = R.calibrate_pace(fake_w, tok)
from datasets import load_dataset
ds = load_dataset("openai/gsm8k", "main", split="train")
by = collections.defaultdict(list)
for i in range(3000):
    t = tok.apply_chat_template([{"role": "user", "content": ds[i]["question"] + "\nPlease reason step by step, and put your final answer within \\boxed{}."}],
                                tokenize=False, add_generation_prompt=True, enable_thinking=True)
    ids = tok(t).input_ids
    by[len(ids)].append((i, ids))
L = max((k for k in by if len(by[k]) >= a.bs), key=lambda k: k if k <= 160 else 0)
items = by[L][:a.bs]
X = torch.tensor([x[1] for x in items], device="cuda")
print("prompt len", L, "train idx", [x[0] for x in items], "w4 linears", n, "weight values differing", wneq, flush=True)
TS = a.steps // 2


class Fake:
    """E-0068's path; kv 'prog' = KV4 with E-0078's shrink (requantize the stored cache at KV2) after TS steps."""

    def __init__(self, kv, state, mode):
        self.cache, self.mode, self.kv = A.make_cache(fake_w), mode, kv
        b = 4 if kv == "prog" else int(kv)
        self.s = Sess61(fake_w, dict(w=4, wq=None, kv=b, state="s8ef" if state == "s8ef" else "fp"))
        self.ctx = sq.apply(fake_w, pace) if state == "pace48" else contextlib.nullcontext()
        self.n = 0

    def step(self, ids):
        lg = P.forward(fake_w, ids, self.cache, self.mode)
        self.s.after_forward(self.cache)
        if self.kv == "prog" and self.n == TS:
            self.s.kv_bits, self.s.kv_done = 2, {}
            self.s.quant_kv(self.cache)
        self.n += 1
        return lg

    def kvt(self):
        return [(self.cache.layers[i].keys, self.cache.layers[i].values) for i in self.s.att]

    def states(self):
        return [self.cache.layers[i].recurrent_states[0] for i in self.s.rec]


class Packed:
    def __init__(self, kv, state, mode):
        self.mode, self.kv, self.state = mode, kv, state
        self.cache = P.PackedCache(model, 4 if kv == "prog" else int(kv), state)
        self.ctx = P.pace_packed(model, pace, self.cache) if state == "pace48" else contextlib.nullcontext()
        self.n = 0

    def step(self, ids):
        lg = P.forward(model, ids, self.cache, self.mode)
        if self.n == 0 and self.state == "s8ef":
            self.cache.set_state("s8ef")
        if self.kv == "prog" and self.n == TS:
            self.cache.requant(2)
        self.n += 1
        return lg

    def kvt(self):
        return [L.dense() for L in self.cache.kv.values()]

    def states(self):
        return [self.cache.get_recurrent_state(i) for i in self.cache.rec]


def rollout(arm, script=None):
    """-> tokens [B, steps], logits at every step (fp32, GPU, kept), runtime."""
    lgs, toks, x = [], [], X
    with arm.ctx:
        t0 = time.time()
        for s in range(a.steps):
            lg = arm.step(x)
            lgs.append(lg.to(torch.float16 if False else torch.float32).cpu())
            t = lg.argmax(-1)
            toks.append(t)
            x = (t if script is None else script[:, s])[:, None]
        kvt, st = [(k.cpu(), v.cpu()) for k, v in arm.kvt()], [z.float().cpu() for z in arm.states()]
    return torch.stack(toks, 1), lgs, kvt, st, time.time() - t0


def compare(name, ref, got, rt, gt, script):
    """ref / got: lists of [B, V] cpu logits."""
    md, ag, flips = [], [], []
    for s, (r, g) in enumerate(zip(ref, got)):
        d = (r - g).abs().amax(-1)
        md.append(d)
        same = r.argmax(-1) == g.argmax(-1)
        ag.append(same)
        for b in torch.nonzero(~same).view(-1).tolist():
            t2 = r[b].topk(2)
            j = int(g[b].argmax())
            flips.append(dict(prompt=b, step=s, ref_tok=int(t2.indices[0]), got_tok=j, ref_margin=float(t2.values[0] - t2.values[1]),
                              ref_gap_to_got=float(r[b].max() - r[b, j]), got_gap_to_ref=float(g[b].max() - g[b, t2.indices[0]]), max_logit_diff=float(d[b])))
    md, ag = torch.stack(md, 1), torch.stack(ag, 1)
    q = lambda p: float(md.flatten().float().quantile(p))  # noqa: E731
    return dict(pair=name, steps=md.shape[1], prompts=md.shape[0], bit_identical_steps=float((md == 0).float().mean()), max_logit_diff=float(md.max()),
                median_max_logit_diff=q(.5), p99=q(.99), argmax_agree=float(ag.float().mean()),
                first_flip_step=[int(torch.nonzero(~r).min()) if (~r).any() else None for r in ag],
                per_prompt_max=[float(z) for z in md.amax(1)], flips=flips)


out = dict(prompt_len=L, train_idx=[x[0] for x in items], w4_values_differing=wneq, steps=a.steps, arms={})
for kv in a.kv.split(","):
    for st in a.states.split(","):
        ref = rollout(Fake(kv, st, "sdpa"))
        sc = ref[0]
        f32 = rollout(Fake(kv, st, "f32"), sc)
        ARM = Packed(kv, st, "packed_deq")
        deq = rollout(ARM, sc)
        opk = []                                               # kernel vs fp32 torch attention on the same packed layer, fp32 out
        for lay in ARM.cache.kv.values():
            q = torch.randn(a.bs, 16, 1, 256, device="cuda") * 4
            z = lay.wk[:, :, :0]
            u, w = P.kernel_attn(lay, q, z, z, 256 ** -.5), P.f32_attn(q, *lay.dense(), 256 ** -.5)
            opk.append(float((u - w).abs().max() / w.abs().max()))
        ARM = None
        pk = rollout(Packed(kv, st, "packed"), sc)
        free = rollout(Packed(kv, st, "packed"))
        n_ref = lambda A_, B_: [int((x != y).sum()) for x, y in zip(A_, B_)]  # noqa: E731
        r = dict(storage_vs_f32=compare("packed_deq vs f32", f32[1], deq[1], 0, 0, sc),
                 kernel=compare("packed vs packed_deq", deq[1], pk[1], 0, 0, sc),
                 attention_arith=compare("f32 vs sdpa", ref[1], f32[1], 0, 0, sc),
                 registered=compare("packed vs sdpa", ref[1], pk[1], 0, 0, sc),
                 final_cache_f32_vs_packed_deq=dict(
                     k_diff=sum(int((x[0] != y[0]).sum()) for x, y in zip(f32[2], deq[2])), v_diff=sum(int((x[1] != y[1]).sum()) for x, y in zip(f32[2], deq[2])),
                     state_diff=sum(n_ref(f32[3], deq[3])), kv_values=sum(x[0].numel() * 2 for x in f32[2]), state_values=sum(x.numel() for x in f32[3])),
                 free_first_divergence=[int(torch.nonzero(u != w).min()) if bool((u != w).any()) else None for u, w in zip(sc, free[0])],
                 kernel_op_relerr=opk, sec=dict(sdpa=ref[4], f32=f32[4], packed_deq=deq[4], packed=pk[4]))
        out["arms"][f"kv{kv}_{st}"] = r
        print(kv, st, {k: (round(v["bit_identical_steps"], 4), round(v["max_logit_diff"], 4), round(v["argmax_agree"], 5)) for k, v in r.items() if isinstance(v, dict) and "argmax_agree" in v},
              r["final_cache_f32_vs_packed_deq"], "free div", r["free_first_divergence"], {k: round(v, 1) for k, v in r["sec"].items()}, flush=True)
        json.dump(out, open(os.path.join(a.out, f"parity_{a.kv.replace(',', '_')}.json"), "w"), indent=1)
        del ref, f32, deq, pk, free
        torch.cuda.empty_cache()
