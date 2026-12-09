"""E-0075 item 3: held-out replay on split B. Every row = (item, config); config = GGA@44's locked allocation (RTN,
StateQuant GGA preset: fp prompt, rounded at the prompt end and after every decoded token) with at most one head
replaced by another menu option (the exchange's x or y), or fp (cid -1: no state rounding, for the stop weights).
fp's own generated tokens (first W) are teacher-forced through each row (E-0067 tf_probe's Force processor); recorded
per row and position: CE of the forced token, p(</think>) + p(<|im_end|>) (stop probability), valid mask.
Writes <out>/replay_<tag>.npz and a json line per batch to stdout."""
import argparse, contextlib, json, os, time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList
import statequant as sq
from statequant.methods_ext.hooks import StatefulMethod, terms
from statequant.schedule import Schedule
import arms as A64
import items as I
import statecodecs as SC
import common as C

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--plan", required=True, help="replay_plan.json")
p.add_argument("--cids", required=True, help="comma list of config ids (-1 = fp)")
p.add_argument("--ids", default=None, help="comma list of item ids (default: the plan's B ids)")
p.add_argument("--W", type=int, default=1024)
p.add_argument("--bs", type=int, default=200)
p.add_argument("--out", required=True)
p.add_argument("--tag", required=True)
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
rp = json.load(open(a.plan))
cfgs = {c["cid"]: c for c in rp["configs"]}
cids = [int(x) for x in a.cids.split(",")]
ids = [int(x) for x in a.ids.split(",")] if a.ids else rp["B_ids"]
fp_rows = {json.loads(l)["idx"]: json.loads(l) for l in open(C.FP_ROWS)}
qtext = {i: q for i, q, _ in I.load("train", ids)}
tok = AutoTokenizer.from_pretrained(a.model)
tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda",
                                             attn_implementation="sdpa").eval()
plan = C.load_plan()


class Mix(StatefulMethod):
    rules = ("delta",)
    needs_calibration = False

    def __init__(self, row_cid):
        self.schedule = Schedule(prefill=1 << 30, decode=1, buffer_bits=0, prompt_end=True)
        self.name, self.layers, self._pd = "mix", {}, {}
        self.set_rows(row_cid)

    def set_rows(self, row_cid):
        self.row_cid = row_cid
        self.fp_rows = torch.tensor([i for i, c in enumerate(row_cid) if c == -1], dtype=torch.long)
        self.ov = {}                                                  # layer -> [(rows, h, opt)]
        for c in set(row_cid):
            if c == -1 or cfgs[c]["l"] is None:
                continue
            rows = torch.tensor([i for i, cc in enumerate(row_cid) if cc == c], dtype=torch.long)
            self.ov.setdefault(cfgs[c]["l"], []).append((rows, cfgs[c]["h"], cfgs[c]["opt"]))

    def step(self, ctx):
        pc, layer, S = ctx.pc, ctx.layer, ctx.S_out
        if ctx.start:
            self.layers.pop(layer, None)
        st = self.layers.get(layer)
        if st is None:
            if not ctx.prompt_end:
                return S
            st = self.layers[layer] = {"t": 0, "pairs": []}
        else:
            lg, k, beta, v, _ = terms(pc)
            av, k, beta, v = lg[:, 0].exp(), k[:, 0], beta[:, 0].float(), v[:, 0]
            if layer in self.ov:
                pr = [(av[..., None] * (x - beta[..., None] * k * (k * x).sum(-1, keepdim=True)), vv)
                      for x, vv in st["pairs"]]
                st["pairs"] = (pr + [(beta[..., None] * k, v)])[-C.M:]
            st["t"] += 1
        key = (layer, S.device)
        if key not in self._pd:
            b, w = plan[layer]
            self._pd[key] = (b.to(S.device), w.to(S.device).float(), C.weyl_phase(S.shape[1], S.shape[2], S.shape[3], S.device))
        bd, wd, ph = self._pd[key]
        out = SC.fit_codes(S, bd, wd, 32, None)[0]
        for rows, h, opt in self.ov.get(layer, []):
            rows = rows.to(S.device)
            xs = S[rows][:, h:h + 1].float()
            if opt == C.PIVOT:
                q = xs.half().float()
            else:
                b, r, pw = C.OPTS[opt]
                R = 0.
                if pw and st["pairs"]:
                    R = sum(x[rows][:, h:h + 1, :, None] * vv[rows][:, h:h + 1, None, :] for x, vv in st["pairs"]).float()
                u = C.weyl_u_t(ph[h:h + 1], st["t"])[None].expand_as(xs) if r == "weyl" else None
                q = SC.fit_codes(xs - R, torch.full((1,), b, device=S.device), wd[h:h + 1], 32, u)[0] + R
            out[rows, h] = q[:, 0]
        if len(self.fp_rows):
            fr = self.fp_rows.to(S.device)
            out[fr] = S[fr].float()
        return out.to(S.dtype)


class Force(LogitsProcessor):
    def __init__(self, forced):
        self.forced, self.s, self.ce, self.ps = forced, 0, [], []

    def __call__(self, input_ids, scores):
        s = self.s
        lp = torch.log_softmax(scores.float(), -1)
        self.ce.append(-lp.gather(1, self.forced[:, s:s + 1])[:, 0])
        self.ps.append(lp[:, C.THINK_END].exp() + lp[:, C.IM_END].exp())
        out = torch.full_like(scores, -float("inf"))
        out.scatter_(1, self.forced[:, s:s + 1], 0.)
        self.s += 1
        return out


rows_all = [(i, c) for c in cids for i in ids]
res = {"item": [], "cid": [], "ce": [], "ps": [], "valid": []}
t_all = time.time()
for b0 in range(0, len(rows_all), a.bs):
    rows = rows_all[b0:b0 + a.bs]
    B = len(rows)
    prompts = [tok.apply_chat_template([{"role": "user", "content": qtext[i] + C.PROMPT_SUFFIX}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=True) for i, _ in rows]
    enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
    T = a.W
    forced = torch.full((B, T), C.EOT, dtype=torch.long)
    valid = torch.zeros(B, T, dtype=torch.bool)
    for j, (i, _) in enumerate(rows):
        g = fp_rows[i]["ids"][:T]
        forced[j, :len(g)] = torch.tensor(g)
        valid[j, :len(g)] = True
    forced = forced.cuda()
    fz = Force(forced)
    meth = Mix([c for _, c in rows])
    cache = A64.make_cache(model)
    t0 = time.time()
    with torch.no_grad(), sq.apply(model, meth):
        model.generate(**enc, past_key_values=cache, max_new_tokens=T, min_new_tokens=T, do_sample=False,
                       pad_token_id=C.EOT, eos_token_id=None, logits_processor=LogitsProcessorList([fz]))
    torch.cuda.synchronize()
    ce = torch.stack(fz.ce, 1)[:, :T].cpu().numpy().astype(np.float32)
    ps = torch.stack(fz.ps, 1)[:, :T].cpu().numpy().astype(np.float32)
    res["item"] += [i for i, _ in rows]; res["cid"] += [c for _, c in rows]
    res["ce"].append(ce); res["ps"].append(ps); res["valid"].append(valid.numpy())
    print(json.dumps({"batch": b0, "B": B, "wall_s": round(time.time() - t0, 1), "s_per_step": round((time.time() - t0) / T, 4),
                      "ce_mean": float(ce[valid.numpy()].mean()),
                      "peak_GiB": round(torch.cuda.max_memory_allocated() / 2 ** 30, 1)}), flush=True)
    del cache
    torch.cuda.empty_cache()
np.savez_compressed(f"{a.out}/replay_{a.tag}.npz", item=np.array(res["item"]), cid=np.array(res["cid"]),
                    ce=np.concatenate(res["ce"]), ps=np.concatenate(res["ps"]), valid=np.concatenate(res["valid"]),
                    wall_s=time.time() - t_all, W=a.W)
print("DONE", round(time.time() - t_all, 1))
