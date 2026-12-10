"""E-0093 step 7: E-0090 arm runner on the batch-invariant hybrid engine hyb93b (uniform arms fp / kv4 / kv3 / kv2).
Same items, prompt template, weights (bf16 | W4 AWQ $QW), KIVI rule (e61, per row own positions), PACE48 state, cap and E-0064
per-item seeded sampler (T 1.0, top-k 20, top-p .95, one float64 draw per item per token from Generator(SEED_BASE + idx)) and
the same output row format as hybrid90.py. Differences: continuous batching (--bs resident rows, B > 32 in 32-slot slices;
a finished row's slot takes the next item), batch-1 prefill, and every decode op on a fixed 32-row shape, so a row's tokens /
logits do not depend on --bs or on the other rows. The sampler runs on the row alone (shape (1, V)).
Use (env: code/env_hybrid.sh):  python $E93/code/run93h.py --arm kv2 --shard 0 --bs 50 --out <dir>"""
import argparse, json, os, time
import torch
p = argparse.ArgumentParser(); p.add_argument('--arm', required=True, choices=['fp', 'kv4', 'kv3', 'kv2']); p.add_argument('--shard', type=int, default=0)
p.add_argument('--bs', type=int, default=50); p.add_argument('--cap', type=int, default=32768); p.add_argument('--smoke', action='store_true')
p.add_argument('--out', required=True); a = p.parse_args()
assert a.smoke or a.cap == 32768
import arms68 as R, mathscore as M, hyb93b as H
from sampler import SEED_BASE, TEMP, reference_warpers, inverse_cdf
os.makedirs(a.out, exist_ok=True); t00 = time.time()
its = json.load(open(os.environ['E90'] + f"/results/items/{'smoke' if a.smoke else 'items'}.json"))
batch = its if a.smoke else its[a.shard * a.bs:(a.shard + 1) * a.bs]; assert batch
fn = f'{a.out}/{a.arm}_s{a.shard}.jsonl'
if os.path.exists(fn.replace('.jsonl', '.info.json')): print('[e93h] exists', fn); raise SystemExit(0)
model, tok = R.load_model(os.environ['M4B'])
assert tok.pad_token_id == M.EOT and tok.eos_token_id == M.IM_END
R.set_weights(model, 'bf16' if a.arm == 'fp' else 'awqgptq4')
pace = None if a.arm == 'fp' else R.calibrate_pace(model, tok)[0]
rt = R.ArmRuntime(model, 'a0' if a.arm == 'fp' else 'a4', pace)
att = H.Engine(model).att; bits = dict(kv4=4, kv3=3, kv2=2).get(a.arm)
eng = H.Engine(model, kvb=None if bits is None else {i: bits for i in att}, pace_on=bits is not None); eng.pad_id = M.EOT
warp = reference_warpers(); dummy = torch.zeros(1, 1, dtype=torch.long)
items = []
for x in batch:
    ids = tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True))['input_ids']
    items.append(dict(ids=ids, cap=a.cap, key=x['idx'], x=x, stops=(M.IM_END,), g=torch.Generator().manual_seed(SEED_BASE + x['idx']), ent=[], marg=[], pt=[]))


def choose(lg, it, n):
    s = lg.float()[None]
    lp = torch.log_softmax(s / TEMP, -1); it['ent'].append(float(-(lp.exp() * lp).sum()))
    tv = torch.topk(s, 2, -1).values; it['marg'].append(float(tv[0, 0] - tv[0, 1]))
    pr = torch.softmax(warp(dummy.to(s.device), s), -1)
    u = torch.rand(1, generator=it['g'], dtype=torch.float64); j = inverse_cdf(pr, u)
    it['pt'].append(float(pr[0, j[0]])); return int(j[0])


out = open(fn + '.tmp', 'w')
def on_done(it):
    x, g = it['x'], it['_gen']; n = len(g)
    out.write(json.dumps(dict(model='hybrid', arm=a.arm, engine='hyb93b', bench='math', id=x['id'], idx=x['idx'], gold=x['gold'], level=x['level'], subject=x['subject'],
              shard=a.shard, cap=a.cap, n_tokens=n, gen_ids=g, prompt_len=len(it['ids']), margins=[round(v, 2) for v in it['marg']],
              lps=[round(float(torch.log(torch.tensor(max(v, 1e-30)))), 3) for v in it['pt']], ents=[round(v, 3) for v in it['ent']],
              text=tok.decode(g, skip_special_tokens=False))) + '\n'); out.flush()


Tmax = ((max(len(it['ids']) for it in items) + a.cap + 16 + 511) // 512) * 512
torch.cuda.set_per_process_memory_fraction(0.95); t0 = time.time()
with torch.no_grad(), rt.context():
    st = eng.run(items, a.bs, Tmax, choose, on_done=on_done, log=lambda m: print(m, flush=True))
torch.cuda.synchronize(); out.close(); os.rename(fn + '.tmp', fn)
info = dict(engine='E-0093 hyb93b (batch-invariant)', arm=a.arm, shard=a.shard, n=len(batch), bs=a.bs, cap=a.cap, wall_s=time.time() - t0, calls=st['calls'],
            peak_gib=torch.cuda.max_memory_allocated() / 2**30, setup_s=t0 - t00, Tmax=Tmax)
json.dump(info, open(fn.replace('.jsonl', '.info.json'), 'w')); print('[e93h]', info, flush=True)
