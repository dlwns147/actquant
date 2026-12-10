"""E-0093 step 5 (e): fixed copy of E-0090 hybrid90.py (uniform kv arms only; KIVI groups / residual window / PACE counter per
row from own positions: fixhybrid93). Everything else verbatim. Output $RAW93/hyb/<arm>_s<k>.jsonl.
--- original docstring ---
E-0090 hybrid runner (from E-0087 hybrid87.py): Qwen3.5-4B, thinking, E-0064 per-item seeded sampler (T 1.0, top-k 20, top-p .95),
one HF batch per (arm, shard), cap 32,768. Arms:
  fp   = E-0068 a0 (BF16 weights and KV, native FP32 state)                         [E-0087's hybrid fp]
  kv4 / kv3 / kv2 = W4 AWQ-only (E-0086 build, $QW) + KIVI KV b (E-0084 / e61: K per channel, V per token, groups of 32,
         last 32 tokens BF16) on every full-attention layer + PACE-4/8 state (E-0068 a4 runtime, calibrated on this W4 model)
  --spec file.json (phase B): same W4 + PACE48, per full-attention layer K bits / V bits {"k": {layer: b}, "v": {layer: b}},
         optional "prog": {"s": s, "lo": 2}: after the call that produced generated token s, every stored group is re-quantized
         to lo bits from its stored values (E-0078 kv78.shrink rule), later groups at lo bits.
Raw rows -> $RAW/<arm>_s<k>.jsonl (+ .info.json), skipped when they exist."""
import argparse, json, os, time
import torch
from transformers import LogitsProcessorList
p = argparse.ArgumentParser(); p.add_argument('--arm', required=True); p.add_argument('--spec'); p.add_argument('--shard', type=int, default=0)
p.add_argument('--bs', type=int, default=50); p.add_argument('--cap', type=int, default=32768); p.add_argument('--smoke', action='store_true')
p.add_argument('--out', required=True); a = p.parse_args()
assert a.smoke or a.cap == 32768
import arms68 as R, mathscore as M
from e61 import Sess61, KV_G, KV_R, fq_asym, fq_masked
import fixhybrid93 as FX
from sampler import SeededSampler
assert os.environ['QW'].endswith('w4-awqonly')
UNI = {'kv4': 4, 'kv3': 3, 'kv2': 2}


class Sess90(Sess61):
    """e61.Sess61 KIVI rule with separate per-layer K / V bits (state rule 'fp': PACE runs in rt.context())."""

    def __init__(self, model, kb, vb):
        super().__init__(model, dict(w=4, wq=None, kv=4, state='fp'))
        self.kb, self.vb = {int(i): int(b) for i, b in kb.items()}, {int(i): int(b) for i, b in vb.items()}
        assert sorted(self.kb) == sorted(self.vb) == self.att, (sorted(self.kb), self.att)

    @torch.no_grad()
    def quant_kv(self, cache, valid=None):
        for i in self.att:
            K, V = cache.layers[i].keys, cache.layers[i].values
            n = K.shape[-2]; target = ((n - KV_R) // KV_G) * KV_G if n > KV_R else 0; d0 = self.kv_done.get(i, 0)
            if target <= d0: continue
            vm = None if valid is None else valid[:, None, d0:target, None]
            K[:, :, d0:target] = fq_masked(K[:, :, d0:target], self.kb[i], KV_G, -2, vm)
            V[:, :, d0:target] = fq_asym(V[:, :, d0:target], self.vb[i], KV_G, -1)
            self.kv_done[i] = target
            self.stats['kv_quant_tokens'] += (target - d0) * (1 if i == self.att[0] else 0)


class Proc90:
    """After every forward call: the KV session (pad positions masked for K); prog: the one re-quantization at call s."""

    def __init__(self, sess, cache, pmask, prog=None):
        self.sess, self.cache, self.pmask, self.prog, self.n, self.switched = sess, cache, pmask, prog, 0, None

    def __call__(self, input_ids, scores):
        T = self.cache.layers[self.sess.att[0]].keys.shape[-2]; B = self.pmask.shape[0]
        v = torch.cat([self.pmask, torch.ones(B, T - self.pmask.shape[1], dtype=torch.bool, device=self.pmask.device)], 1)
        self.sess.after_forward(self.cache, v)
        if self.prog and self.n == self.prog['s']:           # call n produced generated token n+1; s tokens at KV4 -> switch now
            lo = int(self.prog['lo']); self.sess.kb = {i: lo for i in self.sess.att}; self.sess.vb = dict(self.sess.kb)
            self.sess.kv_done = {}; self.sess.quant_kv(self.cache, v); self.switched = dict(call=self.n, T=int(T))
        self.n += 1
        return scores


spec = json.load(open(a.spec)) if a.spec else None
if a.arm in UNI: assert spec is None
elif a.arm != 'fp': assert spec is not None and spec['name'] == a.arm
os.makedirs(a.out, exist_ok=True); torch.cuda.set_per_process_memory_fraction(0.95); t00 = time.time()
its = json.load(open(os.environ['E90'] + f"/results/items/{'smoke' if a.smoke else 'items'}.json"))
batch = its if a.smoke else its[a.shard * a.bs:(a.shard + 1) * a.bs]; assert batch
fn = f'{a.out}/{a.arm}_s{a.shard}.jsonl'
if os.path.exists(fn.replace('.jsonl', '.info.json')): print('[e90] exists', fn); raise SystemExit(0)
model, tok = R.load_model(os.environ['M4B']); tok.padding_side = 'left'
assert tok.pad_token_id == M.EOT and tok.eos_token_id == M.IM_END
ws, winfo = R.set_weights(model, 'bf16' if a.arm == 'fp' else 'awqgptq4'); winfo['build'] = 'bf16' if a.arm == 'fp' else os.environ['QW']
pace = pinfo = None
if a.arm != 'fp': pace, pinfo = R.calibrate_pace(model, tok)
rt = R.ArmRuntime(model, 'a0' if a.arm == 'fp' else 'a4', pace)
enc = tok([tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True) for x in batch], return_tensors='pt', padding=True).to('cuda')
cache = rt.make_cache(); rec = SeededSampler([x['idx'] for x in batch]); pr = []; cfg = dict(kv='bf16')
if a.arm != 'fp':
    sess0 = Sess61(model, dict(w=4, wq=None, kv=4, state='fp')); att = sess0.att
    kb = {i: UNI[a.arm] for i in att} if a.arm in UNI else spec['k']; vb = {i: UNI[a.arm] for i in att} if a.arm in UNI else spec['v']
    assert spec is None, 'E-0093 fixed copy: uniform arms only'
    pads = (enc['attention_mask'] == 0).sum(1).tolist(); assert all(bool(enc['attention_mask'][r, p:].all()) for r, p in enumerate(pads))   # left padding
    sess = FX.Sess93(model, kb, vb, pads); proc = Proc90(sess, cache, enc['attention_mask'].bool(), None)
    pr = [proc]; cfg = dict(k={i: sess.kb[i] for i in att}, v={i: sess.vb[i] for i in att}, prog=None if spec is None else spec.get('prog'))
t0 = time.time()
def beat(ids, sc):
    n = ids.shape[1] - enc['input_ids'].shape[1]
    if n % 2000 == 0: print(f'[e90] {a.arm} s{a.shard} step {n} {time.time() - t0:.0f}s unfinished {int((~(ids[:, enc["input_ids"].shape[1]:] == M.IM_END).any(1)).sum())}', flush=True)
    return sc
import contextlib
with torch.no_grad(), rt.context(), (FX.own_positions(pads) if a.arm != 'fp' else contextlib.nullcontext()):
    out = model.generate(**enc, past_key_values=cache, max_new_tokens=a.cap, do_sample=False, pad_token_id=M.EOT, eos_token_id=M.IM_END, logits_processor=LogitsProcessorList(pr + [beat, rec]))
torch.cuda.synchronize(); wall = time.time() - t0; new = out[:, enc['input_ids'].shape[1]:].tolist()
ent, marg, pt = (torch.stack(x, 1) for x in (rec.ent, rec.marg, rec.p_tok))
with open(fn + '.tmp', 'w') as f:
    for j, (x, g) in enumerate(zip(batch, new)):
        if M.IM_END in g: g = g[:g.index(M.IM_END) + 1]
        n = len(g); rd = lambda t, k: [round(v, k) for v in t[j, :n].tolist()]
        f.write(json.dumps(dict(model='hybrid', arm=a.arm, bench='math', id=x['id'], idx=x['idx'], gold=x['gold'], level=x['level'], subject=x['subject'], shard=a.shard, cap=a.cap, n_tokens=n,
                gen_ids=g, prompt_len=int(enc['attention_mask'][j].sum()), margins=rd(marg, 2), lps=rd(torch.log(pt.clamp_min(1e-30)), 3), ents=rd(ent, 3), text=tok.decode(g, skip_special_tokens=False))) + '\n')
os.rename(fn + '.tmp', fn)
info = dict(fixed='E-0093 fixhybrid93', pads=None if a.arm == 'fp' else pads, arm=a.arm, shard=a.shard, n=len(batch), cap=a.cap, wall_s=wall, steps=len(new[0]), peak_gib=torch.cuda.max_memory_allocated() / 2**30, setup_s=t0 - t00, weights=winfo, pace=pinfo, kvcfg=cfg,
            switched=None if not pr else pr[0].switched, spec=spec)
json.dump(info, open(fn.replace('.jsonl', '.info.json'), 'w'), default=str); print('[e90]', {k: info[k] for k in ('arm', 'shard', 'wall_s', 'steps', 'peak_gib')}, flush=True)
