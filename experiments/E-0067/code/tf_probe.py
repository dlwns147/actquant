"""E-0067 item 3: recency-signature measurability. Teacher-forces fp's own generated tokens (first --T decode positions)
through fp and each quantized arm (same decode path: the state is rounded at the prompt end and every decoded token).
Per item and arm: per-position KL(fp || arm) of the raw next-token distributions, the first position where the arm's
argmax differs from fp's (= where its greedy continuation would leave fp's), and per GDN head the relative Frobenius
error of the stored state vs fp's at decode steps CK. From the fp run: per head the decay time constant
tau_h = 1 / mean_t(-g_t), g_t = -exp(A_log) softplus(a_t + dt_bias) (the model's own gate), over the forced positions.
Writes <out>/tf_<arm>.npz (kl [n, T] fp16, valid [n, T], err [n, len(CK), L, H]) and <out>/tf_summary.json."""
import argparse, json, os, time
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList, cache_utils
import arms as A64
import items as I
import scorer as S
import statecodecs as C
PROMPT_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."

CK = (64, 256, 1024, 2048)
p = argparse.ArgumentParser()
p.add_argument("--fp_rows", required=True)
p.add_argument("--arms", default="gga-rtn,gga-weyl,gga+pw-rtn,gga+pw-weyl,pace48")
p.add_argument("--model", required=True)
p.add_argument("--plan", default="/SSD/actquant_rloop/work/rloop/experiments/E-0067/results/gga_plan.pt")
p.add_argument("--T", type=int, default=2048)
p.add_argument("--n", type=int, default=None)
p.add_argument("--bs", type=int, default=10)
p.add_argument("--out", required=True)
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
fp_rows = [json.loads(l) for l in open(a.fp_rows)]
fp_rows = fp_rows[: a.n] if a.n else fp_rows
qtext = {i: q for i, q, _ in I.load("train", [r["idx"] for r in fp_rows])}
tok = AutoTokenizer.from_pretrained(a.model)
tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda",
                                             attn_implementation="sdpa").eval()
arm_names = ["fp"] + a.arms.split(",")
methods, codecs = {}, {}
for nm in arm_names[1:]:
    if nm == "pace48":
        from datasets import load_dataset
        wt = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")["text"]
        calib = tok("".join(wt), return_tensors="pt").input_ids[0][: 8 * 2048].view(8, 2048)
        methods[nm], _ = A64.pace48_int8buf(model, calib)
    else:
        methods[nm], codecs[nm] = C.make_arm(nm, a.plan)

gdn = [m for m in model.modules() if type(m).__name__.endswith("GatedDeltaNet")]
L, H = len(gdn), gdn[0].num_v_heads
tau_sum = torch.zeros(L, H, dtype=torch.float64, device="cuda"); tau_cnt = [0]
cap = {"on": False, "valid": None, "step": 0}


def gate_hook(li, mod):
    def h(_lin, inp, out):
        if cap["on"] and out.shape[1] == 1:                      # decode steps only
            gm = mod.A_log.float().exp() * F.softplus(out.float() + mod.dt_bias)   # -g  [B, 1, H]
            v = cap["valid"][:, cap["step"]].float()[:, None]                       # current position valid
            tau_sum[li] += (gm[:, 0] * v).sum(0).double()
            if li == 0:
                tau_cnt[0] += int(v.sum())
    return h


hooks = [m.in_proj_a.register_forward_hook(gate_hook(li, m)) for li, m in enumerate(gdn)]

st = {"mode": None, "calls": {}, "fp": {}, "err": None}
Lin = cache_utils.LinearAttentionLayer
orig_upd = Lin.update_recurrent_state


def upd(self, recurrent_states, state_idx=0, **kw):
    li = self._e63_idx
    s = st["calls"].get(li, -1) + 1                               # 0 = prompt, s = decode step s
    st["calls"][li] = s
    if s in CK:
        lj = sorted(st["calls"]).index(li)
        x = recurrent_states.float()
        if st["mode"] == "fp":
            st["fp"][(s, li)] = x.clone()
        else:
            ref = st["fp"][(s, li)]
            st["err"][:, CK.index(s), lj] = ((x - ref).flatten(2).norm(dim=-1) /
                                             ref.flatten(2).norm(dim=-1).clamp_min(1e-30)).cpu()
    return orig_upd(self, recurrent_states, state_idx=state_idx, **kw)


Lin.update_recurrent_state = upd


class Force(LogitsProcessor):
    def __init__(self, forced, mode, lp_fp):
        self.forced, self.mode, self.lp_fp, self.s = forced, mode, lp_fp, 0
        self.kl, self.amax = [], []

    def __call__(self, input_ids, scores):
        s = self.s
        lp = torch.log_softmax(scores.float(), -1)
        if self.mode == "fp":
            if "x" not in self.lp_fp:
                self.lp_fp["x"] = torch.empty(lp.shape[0], self.forced.shape[1], lp.shape[1], dtype=torch.float16,
                                              device=lp.device)
            self.lp_fp["x"][:, s] = lp.half()
            self.kl.append(torch.zeros(len(lp), device=lp.device))
        else:
            ref = self.lp_fp["x"][:, s].float()
            self.kl.append((ref.exp() * (ref - lp)).sum(-1).clamp_min(0))
        self.amax.append(lp.argmax(-1))
        out = torch.full_like(scores, -float("inf"))
        out.scatter_(1, self.forced[:, s:s + 1], 0.)
        self.s += 1
        cap["step"] = min(self.s, self.forced.shape[1] - 1)
        return out


res = {nm: {"kl": [], "valid": [], "err": [], "first_div": [], "idx": []} for nm in arm_names}
walls = {nm: 0.0 for nm in arm_names}
for b0 in range(0, len(fp_rows), a.bs):
    rows = fp_rows[b0:b0 + a.bs]
    B = len(rows)
    prompts = [tok.apply_chat_template([{"role": "user", "content": qtext[r["idx"]] + PROMPT_SUFFIX}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=True) for r in rows]
    enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
    T = min(a.T, max(len(r["ids"]) for r in rows))
    forced = torch.full((B, T), S.EOT, dtype=torch.long)
    valid = torch.zeros(B, T, dtype=torch.bool)
    for j, r in enumerate(rows):
        ids = r["ids"][:T]
        forced[j, :len(ids)] = torch.tensor(ids)
        valid[j, :len(ids)] = True
    forced, valid = forced.cuda(), valid.cuda()
    lp_fp = {}
    st["fp"] = {}
    amax_fp = None
    for nm in arm_names:
        st["mode"], st["calls"] = nm, {}
        st["err"] = torch.full((B, len(CK), L, H), float("nan"))
        fz = Force(forced, "fp" if nm == "fp" else "arm", lp_fp)
        cap.update(on=(nm == "fp"), valid=valid, step=0)
        if nm in codecs:
            codecs[nm].reset_counters()
        cache = A64.make_cache(model)
        t0 = time.time()
        with torch.no_grad():
            import contextlib, statequant as sq
            ctx = sq.apply(model, methods[nm]) if nm != "fp" else contextlib.nullcontext()
            with ctx:
                model.generate(**enc, past_key_values=cache, max_new_tokens=T, min_new_tokens=T, do_sample=False,
                               pad_token_id=S.EOT, eos_token_id=None, logits_processor=LogitsProcessorList([fz]))
        torch.cuda.synchronize(); walls[nm] += time.time() - t0
        kl = torch.stack(fz.kl, 1)[:, :T]
        am = torch.stack(fz.amax, 1)[:, :T]
        if nm == "fp":
            amax_fp = am
        dv = (am != amax_fp) & valid
        first = torch.where(dv.any(1), dv.float().argmax(1), torch.full((B,), -1, device=dv.device))
        res[nm]["kl"].append(np.pad(kl.cpu().numpy().astype(np.float16), ((0, 0), (0, a.T - T))))
        res[nm]["valid"].append(np.pad(valid.cpu().numpy(), ((0, 0), (0, a.T - T))))
        res[nm]["err"].append(st["err"].numpy())
        res[nm]["first_div"] += first.cpu().tolist()
        res[nm]["idx"] += [r["idx"] for r in rows]
        print(json.dumps({"batch": b0, "arm": nm, "T": T, "wall_s": round(time.time() - t0, 1),
                          "kl_mean": float(kl[valid].mean()), "first_div_median": float(first.float().median()),
                          "err_ck_mean": [float(np.nanmean(st["err"][:, c].numpy())) for c in range(len(CK))]}), flush=True)
    del lp_fp
    torch.cuda.empty_cache()

for h in hooks:
    h.remove()
Lin.update_recurrent_state = orig_upd
tau = (tau_cnt[0] / tau_sum).cpu().numpy()                            # tokens
for nm in arm_names:
    np.savez_compressed(f"{a.out}/tf_{nm}.npz", kl=np.concatenate(res[nm]["kl"]), valid=np.concatenate(res[nm]["valid"]),
                        err=np.concatenate(res[nm]["err"]), first_div=np.array(res[nm]["first_div"]),
                        idx=np.array(res[nm]["idx"]), CK=np.array(CK), tau=tau)
json.dump({"arms": arm_names, "n": len(fp_rows), "T": a.T, "CK": CK, "wall_s": walls, "L": L, "H": H,
           "tau_quantiles": np.quantile(tau, [0, .1, .5, .9, 1]).tolist()}, open(f"{a.out}/tf_summary.json", "w"), indent=1)
print("done", walls)
