"""E-0128 p61 step 1 (gs15 aqrl_main, cwd /SSD/actquant_rloop/E-0128, vllm-venv python): the 128 p47 WikiText-2 windows (p47/calib_wt2_ids.pt, 2048 tokens each) cut as
prompt = first 2048 - D tokens, gen_ids = last D tokens, D in {32, 128}. Writes p61/traces_D<D>.json, p61/items_D<D>.json (raw prompt_ids mode of strided128_p44.py), p61/sub_b<h>.json (4 batches of 32 windows)."""
import json, torch, os
W = torch.load('p47/calib_wt2_ids.pt').tolist(); assert len(W) == 128 and all(len(w) == 2048 for w in W)
os.makedirs('p61', exist_ok=True)
for D in (32, 128):
    tr = [dict(id=f'wt2|{k}', n_in=2048 - D, n_gen=D, finish='stop', gen_ids=w[2048 - D:]) for k, w in enumerate(W)]
    it = [dict(id=f'wt2|{k}', user='', prompt_ids=w[:2048 - D]) for k, w in enumerate(W)]
    json.dump(tr, open(f'p61/traces_D{D}.json', 'w')); json.dump(it, open(f'p61/items_D{D}.json', 'w'))
for h in range(4): json.dump(list(range(h, 128, 4)), open(f'p61/sub_b{h}.json', 'w'))
print('ok')
