"""E-0091 hybrid runner (Qwen3.5-4B; E-0090 hybrid90.py arm code: arms68 runtime, e61 KIVI session, PACE48 state), one arm, greedy,
non-thinking (the prompt text carries the chat template, enable_thinking=False). Arms:
  fp  = BF16 weights + BF16 KV + FP32 state (E-0068 a0)
  kv4 / kv2 = W4 AWQ-only ($QW, E-0086 build) + KIVI K per channel / V per token, groups 32, last 32 tokens BF16 (E-0084 / e61) on every
        full-attention layer + PACE-4/8 state (E-0068 a4 runtime, calibrated on this W4 model)
HF generate per (task, L) group, items sorted by prompt length, batches of --bs for the short tasks and of 1 for html_to_tsv (exec_1 smoke:
bs 2 at 23K prompts OOM under a 20 GiB cap) (left padding; K of pad positions masked as E-0090).
Signals: a recorder that leaves the scores unchanged (entropy, top1-top2 raw-logit margin, log-prob of the chosen = argmax token).
Raw rows -> <out>/hybrid/<arm>.jsonl appended per batch (resumable: finished ids skipped)."""
import argparse, json, os, time
import torch
from transformers import LogitsProcessorList
p = argparse.ArgumentParser(); p.add_argument('--arm', required=True); p.add_argument('--out', required=True); p.add_argument('--smoke', action='store_true')
p.add_argument('--bs', type=int, default=4); p.add_argument('--tasks', default='vt,mk3,qa1,qa2,qa3,html_0.5k,html_2k'); p.add_argument('--mem_gib', type=float, default=60.0)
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
its = json.load(open(f"/SSD/actquant_rloop/E-0091/items/{'smoke_' if a.smoke else ''}hybrid.json")); its = [x for x in its if x['task'] in a.tasks.split(',')]
os.makedirs(f'{a.out}/hybrid', exist_ok=True); fn = f'{a.out}/hybrid/{a.arm}.jsonl'
done = {json.loads(l)['id'] for l in open(fn)} if os.path.exists(fn) else set(); its = [x for x in its if x['id'] not in done]
if not its: print('[e91] nothing to do', fn); raise SystemExit(0)
model, tok = R.load_model(os.environ['M4B']); tok.padding_side = 'left'
assert tok.pad_token_id == M.EOT and tok.eos_token_id == M.IM_END
ws, winfo = R.set_weights(model, 'bf16' if a.arm == 'fp' else 'awqgptq4'); winfo['build'] = 'bf16' if a.arm == 'fp' else os.environ['QW']
pace = pinfo = None
if a.arm != 'fp': pace, pinfo = R.calibrate_pace(model, tok)
rt = R.ArmRuntime(model, 'a0' if a.arm == 'fp' else 'a4', pace)
print(f'[e91] hybrid {a.arm} ready {time.time() - t00:.0f}s items {len(its)}', flush=True)
for x in its: x['n_tok'] = len(tok(x['prompt'], add_special_tokens=False).input_ids)
order = []
for x in its:
    k = (x['task'], x['L'])
    if k not in order: order.append(k)
for k in order:
    grp = sorted([x for x in its if (x['task'], x['L']) == k], key=lambda x: x['n_tok']); cap = grp[0]['cap']; tg = time.time()
    bs = 1 if k[0].startswith('html') else a.bs
    for b0 in range(0, len(grp), bs):
        batch = grp[b0:b0 + bs]; torch.cuda.reset_peak_memory_stats()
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
                f.write(json.dumps(dict(model='hybrid', arm=a.arm, task=x['task'], L=x['L'], tier=x['tier'], id=x['id'], idx=x['idx'], gold=x['gold'], question=x.get('question'),
                        cap=cap, gen_ids=g, n_tokens=n, hit_cap=not stop, stop=M.IM_END if stop else None, prompt_len=int(enc['attention_mask'][j].sum()),
                        margins=rd(marg, 2), lps=rd(lps, 3), ents=rd(ent, 3), first_margin=round(float(marg[j, 0]), 2), text=tok.decode(body, skip_special_tokens=True),
                        batch_wall_s=wall, batch_n=len(batch), peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30)) + '\n')
        del cache, out; torch.cuda.empty_cache()
    with open(f'{a.out}/hybrid/timing.jsonl', 'a') as f:
        f.write(json.dumps(dict(arm=a.arm, task=k[0], L=k[1], cap=cap, n=len(grp), bs=bs, sec=time.time() - tg, weights=winfo, pace=pinfo is not None)) + '\n')
    print(f'[e91] hybrid {a.arm} {k} n={len(grp)} {time.time() - tg:.0f}s', flush=True)
print(f'[e91] hybrid {a.arm} finished {time.time() - t00:.0f}s', flush=True)
