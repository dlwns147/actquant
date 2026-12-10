"""E-0091 rev 5 hybrid runner (Qwen3.5-4B; arm code of hybrid91.py = E-0090 hybrid90.py: arms68 runtime, e61 KIVI session, PACE48 state),
one arm, greedy, non-thinking. Arms: fp = BF16 + BF16 KV + FP32 state (E-0068 a0); kv4 / kv2 = W4 AWQ-only ($QW, E-0086 build) + KIVI
(K per channel / V per token, groups 32, last 32 tokens BF16) on every full-attention layer + PACE-4/8 state (E-0068 a4 runtime).
--sel smoke | timing | rest (as run5d.py; n per cell from results/plan.json). HF generate per cell, items sorted by prompt length, batches of
--bs_a (cell A) / --bs_b (cell B); a batch that runs out of memory is split in halves and retried (logged). Left padding, pad K masked (E-0090).
Signals: recorder that leaves the scores unchanged (entropy, top1-top2 margin, log-prob of the argmax token).
Rows -> <out>/hybrid/<arm>.jsonl appended per batch (resumable); timing per cell -> <out>/hybrid/timing.jsonl."""
import argparse, json, os, time
import torch
from transformers import LogitsProcessorList
p = argparse.ArgumentParser(); p.add_argument('--arm', required=True); p.add_argument('--out', required=True); 
p.add_argument('--sel', required=True, choices=['smoke', 'timing', 'rest']); p.add_argument('--bs_a', type=int, default=4); p.add_argument('--bs_b', type=int, default=16)
p.add_argument('--mem_gib', type=float, default=88.0); p.add_argument('--cap_override', type=int, default=0)
a = p.parse_args()
torch.cuda.set_per_process_memory_fraction(min(1.0, a.mem_gib * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory))
import arms68 as R, mathscore as M
from e61 import Sess61
assert os.environ['QW'].endswith('w4-awqonly')
UNI = {'kv4': 4, 'kv2': 2}; assert a.arm in UNI or a.arm == 'fp'


class Sess91(Sess61):
    """E-0090 Sess90 with uniform bits (per-layer K / V bits; state rule 'fp': PACE runs in rt.context())."""
    def __init__(self, model, b):
        super().__init__(model, dict(w=4, wq=None, kv=b, state='fp'))


class Proc91:
    """After every forward call: the KV session (pad positions masked for K) = E-0090 Proc90 without the prog switch."""
    def __init__(self, sess, cache, pmask):
        self.sess, self.cache, self.pmask = sess, cache, pmask

    def __call__(self, input_ids, scores):
        T = self.cache.layers[self.sess.att[0]].keys.shape[-2]; B = self.pmask.shape[0]
        v = torch.cat([self.pmask, torch.ones(B, T - self.pmask.shape[1], dtype=torch.bool, device=self.pmask.device)], 1)
        self.sess.after_forward(self.cache, v)
        return scores


class Rec:
    def __init__(self): self.ent, self.marg, self.lp = [], [], []

    def __call__(self, input_ids, scores):
        s = scores.float(); lp = torch.log_softmax(s, -1); tv = s.topk(2, -1).values
        self.ent.append(-(lp.exp() * lp).sum(-1)); self.marg.append(tv[:, 0] - tv[:, 1]); self.lp.append(lp.max(-1).values)
        return scores


t00 = time.time()
I = '/SSD/actquant_rloop/E-0091/items'
if a.sel == 'smoke': its = json.load(open(f'{I}/r5_smoke_hybrid.json'))
else:
    its = json.load(open(f'{I}/r5_hybrid.json'))
    if a.sel == 'timing': its = [x for x in its if x['order'] < 8]
    else:
        n = json.load(open('/SSD/actquant_rloop/work/rloop/experiments/E-0091/results/plan.json'))['n_rest']['hybrid']; its = [x for x in its if 8 <= x['order'] < 8 + n[x['cell']]]
if a.cap_override: [x.update(cap=a.cap_override) for x in its]
os.makedirs(f'{a.out}/hybrid', exist_ok=True); fn = f'{a.out}/hybrid/{a.arm}.jsonl'
done = {json.loads(l)['id'] for l in open(fn)} if os.path.exists(fn) else set(); its = [x for x in its if x['id'] not in done]
if not its: print('[e91] nothing to do', fn); raise SystemExit(0)
model, tok = R.load_model(os.environ['M4B']); tok.padding_side = 'left'
assert tok.pad_token_id == M.EOT and tok.eos_token_id == M.IM_END
ws, winfo = R.set_weights(model, 'bf16' if a.arm == 'fp' else 'awqgptq4'); winfo['build'] = 'bf16' if a.arm == 'fp' else os.environ['QW']
pace = pinfo = None
if a.arm != 'fp': pace, pinfo = R.calibrate_pace(model, tok)
rt = R.ArmRuntime(model, 'a0' if a.arm == 'fp' else 'a4', pace); t_load = time.time() - t00
print(f'[e91] hybrid {a.arm} {a.sel} ready {t_load:.0f}s items {len(its)}', flush=True)
for x in its: x['n_tok'] = len(tok(x['prompt'], add_special_tokens=False).input_ids)


def gen(batch, cap):
    torch.cuda.reset_peak_memory_stats()
    enc = tok([x['prompt'] for x in batch], return_tensors='pt', padding=True, add_special_tokens=False).to('cuda')
    cache = rt.make_cache(); rec = Rec(); pr = []
    if a.arm != 'fp':
        sess = Sess91(model, UNI[a.arm]); pr = [Proc91(sess, cache, enc['attention_mask'].bool())]
    t0 = time.time()
    with torch.no_grad(), rt.context():
        out = model.generate(**enc, past_key_values=cache, max_new_tokens=cap, do_sample=False, pad_token_id=M.EOT, eos_token_id=M.IM_END,
                             logits_processor=LogitsProcessorList(pr + [rec]))
    torch.cuda.synchronize(); wall = time.time() - t0; new = out[:, enc['input_ids'].shape[1]:].tolist()
    ent, marg, lps = (torch.stack(v, 1).cpu() for v in (rec.ent, rec.marg, rec.lp))
    with open(fn, 'a') as f:
        for j, (x, g) in enumerate(zip(batch, new)):
            stop = M.IM_END in g
            if stop: g = g[:g.index(M.IM_END) + 1]
            else: g = [t for t in g if t != M.EOT] if M.EOT in g else g
            n = len(g); rd = lambda t, q: [round(v, q) for v in t[j, :n].tolist()]; body = g[:-1] if stop else g
            f.write(json.dumps(dict(model='hybrid', arm=a.arm, task=x['task'], cell=x['cell'], L=x['cell'], tier=x['tier'], phase=x['phase'], order=x['order'], id=x['id'], idx=x['idx'],
                    cap=cap, gen_ids=g, n_tokens=n, hit_cap=not stop, stop=M.IM_END if stop else None, prompt_len=int(enc['attention_mask'][j].sum()),
                    margins=rd(marg, 2), lps=rd(lps, 3), ents=rd(ent, 3), first_margin=round(float(marg[j, 0]), 2), text=tok.decode(body, skip_special_tokens=True),
                    batch_wall_s=wall, batch_n=len(batch), peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30)) + '\n')
    del cache, out; torch.cuda.empty_cache()


def run_batch(batch, cap):
    try:
        gen(batch, cap)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        if len(batch) == 1: raise
        print(f'[e91] OOM at batch {len(batch)}: split', flush=True); h = len(batch) // 2
        run_batch(batch[:h], cap); run_batch(batch[h:], cap)


for cell in ('A', 'B'):
    grp = sorted([x for x in its if x['cell'] == cell], key=lambda x: x['n_tok'])
    if not grp: continue
    cap = grp[0]['cap']; tg = time.time(); bs = a.bs_a if cell == 'A' else a.bs_b
    for b0 in range(0, len(grp), bs): run_batch(grp[b0:b0 + bs], cap)
    with open(f'{a.out}/hybrid/timing.jsonl', 'a') as f:
        f.write(json.dumps(dict(model='hybrid', arm=a.arm, sel=a.sel, cell=cell, cap=cap, n=len(grp), bs=bs, sec=time.time() - tg, load_sec=t_load, weights=winfo, pace=pinfo is not None, end=time.time())) + '\n')
    print(f'[e91] hybrid {a.arm} {a.sel} cell {cell} n={len(grp)} bs={bs} {time.time() - tg:.0f}s', flush=True)
print(f'[e91] hybrid {a.arm} {a.sel} finished {time.time() - t00:.0f}s', flush=True)
