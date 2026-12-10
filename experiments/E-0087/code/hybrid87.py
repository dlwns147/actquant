"""E-0087 hybrid runner (from E-0078 run78.py): Qwen3.5-4B, one arm, one HF batch per benchmark, thinking, E-0064 sampler (T 1.0, top-k 20, top-p .95).
fp = E-0068 a0 (BF16 W / KV, native FP32 state); kv2 = W4 + KIVI KV2 + PACE48 (E-0078's kv2). Whole-batch files, skipped when they exist."""
import argparse, json, os, time
import numpy as np, torch
from transformers import LogitsProcessorList
import arms68 as R, mathscore as M
from e61 import Sess61
from sampler import SeededSampler
p = argparse.ArgumentParser(); p.add_argument('--arm', required=True, choices=['fp', 'kv2']); p.add_argument('--benches', default='math,gpqa,aime')
p.add_argument('--cap', type=int, default=32768); p.add_argument('--smoke', action='store_true'); p.add_argument('--out', required=True); a = p.parse_args()
assert a.smoke or a.cap == 32768
os.makedirs(a.out, exist_ok=True); torch.cuda.set_per_process_memory_fraction(0.95); t00 = time.time()
its = json.load(open(os.environ['E87'] + f"/results/items/{'smoke' if a.smoke else 'items'}.json"))
todo = [b for b in (['math,gpqa,aime'] if a.smoke else a.benches.split(',')) if not os.path.exists(f"{a.out}/hybrid_{a.arm}_{'all' if a.smoke else b}.info.json")]
if not todo: raise SystemExit(0)
model, tok = R.load_model(os.environ['M4B']); tok.padding_side = 'left'
assert tok.pad_token_id == M.EOT and tok.eos_token_id == M.IM_END
pinfo = pace = None
ws, winfo = R.set_weights(model, 'bf16' if a.arm == 'fp' else 'awqgptq4')
if a.arm == 'kv2': pace, pinfo = R.calibrate_pace(model, tok)
rt = R.ArmRuntime(model, 'a0' if a.arm == 'fp' else 'a4', pace)
for b in todo:
    batch = [x for x in its if x['bench'] in b.split(',')]; name = 'all' if a.smoke else b
    enc = tok([tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True) for x in batch], return_tensors='pt', padding=True).to('cuda')
    cache = rt.make_cache(); rec = SeededSampler([x['idx'] for x in batch]); pr = []
    if a.arm == 'kv2': pr = [R.SessProc(Sess61(model, dict(w=4, wq=None, kv=2, state='fp')), cache, enc['attention_mask'].bool())]      # state = PACE in rt.context()
    t0 = time.time(); last = [t0]
    def beat(ids, sc):
        n = ids.shape[1] - enc['input_ids'].shape[1]
        if n % 2000 == 0: print(f'[e87] hybrid {a.arm} {name} step {n} {time.time() - t0:.0f}s unfinished {int((~(ids[:, enc["input_ids"].shape[1]:] == M.IM_END).any(1)).sum())}', flush=True)
        return sc
    with torch.no_grad(), rt.context():
        out = model.generate(**enc, past_key_values=cache, max_new_tokens=a.cap, do_sample=False, pad_token_id=M.EOT, eos_token_id=M.IM_END, logits_processor=LogitsProcessorList(pr + [beat, rec]))
    torch.cuda.synchronize(); wall = time.time() - t0; new = out[:, enc['input_ids'].shape[1]:].tolist()
    ent, marg, pt = (torch.stack(x, 1) for x in (rec.ent, rec.marg, rec.p_tok))
    fn = f'{a.out}/hybrid_{a.arm}_{name}.jsonl'
    with open(fn + '.tmp', 'w') as f:
        for j, (x, g) in enumerate(zip(batch, new)):
            if M.IM_END in g: g = g[:g.index(M.IM_END) + 1]
            n = len(g); rd = lambda t, k: [round(v, k) for v in t[j, :n].tolist()]
            f.write(json.dumps(dict(model='hybrid', arm=a.arm, bench=x['bench'], id=x['id'], gold=x['gold'], level=x['level'], subject=x['subject'], cap=a.cap, n_tokens=n, gen_ids=g, prompt_len=int(enc['attention_mask'][j].sum()),
                    margins=rd(marg, 2), lps=rd(torch.log(pt.clamp_min(1e-30)), 3), ents=rd(ent, 3), text=tok.decode(g, skip_special_tokens=False))) + '\n')
    os.rename(fn + '.tmp', fn)
    info = dict(model='hybrid', arm=a.arm, bench=name, n=len(batch), B=len(batch), cap=a.cap, wall_s=wall, steps=len(new[0]), peak_gib=torch.cuda.max_memory_allocated() / 2**30, setup_s=t0 - t00, weights=winfo, pace=pinfo)
    json.dump(info, open(fn.replace('.jsonl', '.info.json'), 'w'), default=str); print('[e87]', {k: info[k] for k in ('arm', 'bench', 'wall_s', 'steps', 'peak_gib')}, flush=True)
    del cache, out, rec, pr, enc; torch.cuda.empty_cache()
