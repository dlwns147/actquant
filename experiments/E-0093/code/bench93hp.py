"""E-0093 step 8 speed / memory of engine93hp: B = 50 E-0090 items (shard 0), arm W4 + KIVI2 (Hadamard) + PACE48 (--arm kv2p) or
W4 + KIVI4 (--arm kv4), greedy, no stop, --n new tokens per item, slot buffers / packed capacity for max_prompt + 32,768 (32K cap).
--mode eager | graph (packed engine) | fakeR (rotated fake engine, BF16 slot buffers). One mode per process (clean peak).
tokens/s = B * n / wall (prefill included); peak = torch.cuda.max_memory_allocated."""
import argparse, json, os, time
import torch
p = argparse.ArgumentParser(); p.add_argument('--n', type=int, default=1024); p.add_argument('--bs', type=int, default=50)
p.add_argument('--arm', default='kv2p', choices=['kv2p', 'kv4']); p.add_argument('--mode', default='eager', choices=['eager', 'graph', 'fakeR'])
p.add_argument('--out', required=True); a = p.parse_args()
import arms68 as R, hyb93b as H, hyb93hp as HP
pace_on = a.arm == 'kv2p'; bits = 2 if pace_on else 4
model, tok = R.load_model(os.environ['M4B'])
if a.mode == 'fakeR': R.set_weights(model, 'awqgptq4')
pace = R.calibrate_pace(model, tok)[0] if pace_on else None
if a.mode != 'fakeR':
    R.set_weights(model, 'awqgptq4'); n4 = HP.load_w4_packed(model, os.environ.get('W4P', '/SSD/huggingface/actquant_E-0080/w4packed.safetensors'))
for q in model.parameters(): q.requires_grad_(False)
torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated() / 2**30
rt = R.ArmRuntime(model, 'a4' if pace_on else 'a0', pace)
its = json.load(open(os.environ['E90'] + '/results/items/items.json'))[:a.bs]
ids = [tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True))['input_ids'] for x in its]
att = H.Engine(model).att; kvb = {i: bits for i in att}
eng = HP.EngineR(model, kvb=kvb, pace_on=pace_on) if a.mode == 'fakeR' else HP.EnginePK(model, kvb=kvb, pace_on=pace_on, graph=a.mode == 'graph')
Tmax = ((max(map(len, ids)) + 32768 + 16 + 511) // 512) * 512
items = [dict(ids=x, cap=a.n, key=k) for k, x in enumerate(ids)]
torch.cuda.synchronize(); t0 = time.time()
with torch.no_grad(), rt.context():
    st = eng.run(items, a.bs, Tmax, H.greedy, log=lambda m: print(m, flush=True))
torch.cuda.synchronize(); wall = time.time() - t0
res = dict(mode=a.mode, arm=a.arm, B=a.bs, n=a.n, Tmax=Tmax, wall_s=wall, tok_s=a.bs * a.n / wall, calls=st['calls'],
           peak_gib=torch.cuda.max_memory_allocated() / 2**30, weights_gib=base, gpu=torch.cuda.get_device_name(),
           graph=getattr(eng, 'graph_info', None))
json.dump(res, open(a.out, 'w')); print('[bench8]', res, flush=True)
