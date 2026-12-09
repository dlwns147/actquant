"""Sanity test of the progressive cache (2 smoke TRAIN prompts, left-padded; greedy, T_s = 300, 360 tokens).
A. static KV4 and prog are identical in cache, tokens and scores through call T_s (before the shrink).
B. after the shrink, every quantized K / V entry == fresh KV2 quantization of the FP values the KV4 arm wrote (captured
   just before each KIVI write), and the FP window is untouched.
C. at the last call: groups completed after the shrink are KV2 (<= 4 distinct values per group).
D. known-answer contrast for the survivor formula (analysis78.contrast)."""
import json, os, torch
from transformers import LogitsProcessorList
import arms68 as R, e61, items78
from e61 import Sess61, KV_G
from kv78 import KVProc
from sampler import SeededSampler
TS, CAP = 300, 360
SUF = "\nPlease reason step by step, and put your final answer within \\boxed{}."
model, tok = R.load_model(os.environ["M4B"]); tok.padding_side = "left"
R.set_weights(model, "awqgptq4")
pace, _ = R.calibrate_pace(model, tok); rt = R.ArmRuntime(model, "a4", pace)
items = items78.load(True)
enc = tok([tok.apply_chat_template([{"role": "user", "content": x[1] + SUF}], tokenize=False, add_generation_prompt=True,
           enable_thinking=True) for x in items], return_tensors="pt", padding=True).to("cuda")


class Cap(Sess61):                                   # captures FP values at each KIVI write
    def quant_kv(self, cache, valid=None):
        if getattr(self, "capture", True):
            self.fp = getattr(self, "fp", {})
            for i in self.att:
                n = cache.layers[i].keys.shape[-2]; t = ((n - 32) // 32) * 32 if n > 32 else 0; d = self.kv_done.get(i, 0)
                if t > d:
                    self.fp.setdefault(i, []).append((cache.layers[i].keys[:, :, d:t].clone(), cache.layers[i].values[:, :, d:t].clone()))
        super().quant_kv(cache, valid)


class P(KVProc):
    def __call__(self, ids, sc):
        if self.n != self.ts:
            return super().__call__(ids, sc)
        s = self.sess; v = self.valid()
        s.after_forward(self.cache, v); s.capture = False
        self.pre = {i: (self.cache.layers[i].keys.clone(), self.cache.layers[i].values.clone(), s.kv_done[i]) for i in s.att}
        self.vm = v
        s.after_forward = lambda c, vv, record=False: None   # already applied
        r = super().__call__(ids, sc)
        del s.after_forward
        self.post = {i: (self.cache.layers[i].keys.clone(), self.cache.layers[i].values.clone()) for i in s.att}
        return r


def go(prog):
    cache = rt.make_cache(); s = Cap(model, dict(w=4, wq=None, kv=4, state="fp"))
    pr = P(s, cache, enc["attention_mask"].bool(), TS, CAP, prog); rec = SeededSampler([x[0] for x in items])
    with torch.no_grad(), rt.context():
        out = model.generate(**enc, past_key_values=cache, max_new_tokens=CAP, do_sample=False, pad_token_id=tok.pad_token_id,
                             eos_token_id=tok.eos_token_id, logits_processor=LogitsProcessorList([pr, rec]))
    return pr, out[:, enc["input_ids"].shape[1]:], torch.stack(rec.marg, 1), s, cache


p4, o4, m4, s4, c4 = go(False); pp, op, mp, sp, cp = go(True)
res = {"steps": [o4.shape[1], op.shape[1]], "padding": enc["attention_mask"].sum(1).tolist()}
res["A_tokens_identical_to_Ts+1"] = bool(torch.equal(o4[:, :TS + 1], op[:, :TS + 1]))
res["A_margins_identical_to_Ts+1"] = bool(torch.equal(m4[:, :TS + 1], mp[:, :TS + 1]))
res["A_cache_identical_at_Ts"] = all(torch.equal(p4.pre[i][j], pp.pre[i][j]) for i in s4.att for j in (0, 1))
tot = neq = 0; worst = 0.0; win = True; q4ne = 0
for i in sp.att:
    d = pp.pre[i][2]
    for j, dim in ((0, -2), (1, -1)):
        fp = torch.cat([x[j] for x in sp.fp[i] ], 2)[:, :, :d]
        vm = pp.vm[:, None, :d, None] if j == 0 else None
        fresh = e61.fq_masked(fp, 2, KV_G, dim, vm)
        got = pp.post[i][j][:, :, :d]
        assert fresh.shape == got.shape
        # batch row with no padding and the padded row both included; K pad entries are unquantized in both
        tot += got.numel(); ne = fresh != got; neq += int(ne.sum())
        if ne.any():
            step = torch.where(ne, (fresh.float()-got.float()).abs(), 0.); fr = fp.float().movedim(dim,-1).reshape(-1, KV_G); g2 = ne.movedim(dim,-1).reshape(-1, KV_G); b = g2.any(-1)
            gg = fr[b]; rng = gg.amax(-1)-gg.amin(-1); mag = gg.abs().amax(-1); y = ((gg-gg.amin(-1,keepdim=True))/(rng[:,None]/15))[g2[b]]
            near = (y[:,None]-torch.tensor([2.5,7.5,12.5],device=y.device)).abs().amin(1)
            res.setdefault('B_diag', []).append([i, 'KV'[j], int(ne.sum()), 'groups', int(b.sum()), 'dist_to_threshold_in_KV4_steps median/max', float(near.median()), float(near.max()), 'bf16ulp/KV4step median', float((mag*2**-8/(rng/15)).median()), 'pad_row_share', float(ne[0].sum()/ne.sum())])
            worst = max(worst, float((fresh.float() - got.float()).abs().max()))
        q4ne += int((got != pp.pre[i][j][:, :, :d]).sum())
        win &= torch.equal(pp.post[i][j][:, :, d:], pp.pre[i][j][:, :, d:])
res.update(B_entries=tot, B_mismatch=neq, B_mismatch_frac=neq / tot, B_max_abs=worst, B_fp_window_untouched=win,
           B_entries_changed_by_shrink_frac=q4ne / tot)
n = sp.kv_done[sp.att[0]]; d0 = pp.pre[sp.att[0]][2]
late = cp.layers[sp.att[0]].keys[0, :, d0:n].movedim(-2, -1).reshape(-1, KV_G)
res["C_late_groups"] = late.shape[0]; res["C_max_distinct"] = max((len(set(r.tolist())) for r in late[:2000]), default=0)
res["bytes"] = pp.bytes
from analysis78 import contrast
res["D_known"] = contrast([1, 1, 0, 1], [0, 1, 0, 0]); res["D_expected"] = 0.5
json.dump(res, open(os.environ["E78"] + "/results/smoke/unit.json", "w"), indent=1); print(json.dumps(res, indent=1))
