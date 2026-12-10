"""E-0092 step 1b (project env, cwd = search_tf5, E-0085 env.sh): build E-0085's W4 arm weights (project AWQ table, asym
clip, all linears 4-bit g128) with E-0085's build_ev / arch_of, and save them as a dequantized BF16 HF checkpoint
(only the keys of the original checkpoint) for vLLM. KV quantization is not part of the weights."""
import json, os, sys, shutil, time, torch
sys.path.insert(0, os.getcwd())
import engine85 as G
from safetensors.torch import save_file
from safetensors import safe_open
out = sys.argv[1]; src = '/SSD/huggingface/Qwen/Qwen3-8B'; os.makedirs(out, exist_ok=True); t0 = time.time()
ev, cfg = G.build_ev(); arch = G.arch_of('w4kv2', cfg['linear']); model = ev.sample(arch)
sd = model.state_dict()
idx = json.load(open(f'{src}/model.safetensors.index.json'))['weight_map']
keys = sorted(idx); miss = [k for k in keys if k not in sd and not k.startswith('lm_head')]
print('missing', miss[:10], len(miss), flush=True); assert not miss
shards, cur, size, n = {}, {}, 0, 0; wm = {}
changed = {}
for k in keys:
    t = (sd[k] if k in sd else sd['model.embed_tokens.weight']).detach().to(torch.bfloat16).contiguous().cpu()
    with safe_open(f"{src}/{idx[k]}", 'pt') as f: o = f.get_tensor(k)
    kind = k.split('.')[-2] if k.endswith('weight') else k
    changed.setdefault(kind, []).append((t.float() - o.float()).abs().max().item())
    cur[k] = t; size += t.numel() * 2
    if size > 4e9: fn = f'model-{n:05d}.safetensors'; save_file(cur, f'{out}/{fn}', metadata={'format': 'pt'}); wm.update({x: fn for x in cur}); cur, size, n = {}, 0, n + 1
if cur: fn = f'model-{n:05d}.safetensors'; save_file(cur, f'{out}/{fn}', metadata={'format': 'pt'}); wm.update({x: fn for x in cur})
json.dump({'metadata': {}, 'weight_map': wm}, open(f'{out}/model.safetensors.index.json', 'w'))
for f in os.listdir(src):
    if f.endswith('.json') and f != 'model.safetensors.index.json' or f in ('merges.txt', 'vocab.json', 'tokenizer.json'): shutil.copy(f'{src}/{f}', out)
json.dump(dict(arm='w4 (E-0085 arch_of w4kv2, weights only)', awq_table=ev.awq_tm is not None, max_abs_change={k: max(v) for k, v in changed.items()},
               n_changed={k: sum(x > 0 for x in v) for k, v in changed.items()}, sec=time.time() - t0), open(f'{out}/E0092_export.json', 'w'), indent=1)
print(open(f'{out}/E0092_export.json').read())
