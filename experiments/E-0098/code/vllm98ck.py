"""E-0098 exec_17: export the W4 awqclipstd weights as a bf16 HF checkpoint stock vLLM can load.
The packed engine's w4c path runs W4Linear whose dense() == the fake bf16 awqclipstd weight bitwise (engine93hq.W4Swap.check); those fake
weights are $QW/w4.safetensors (keys model.layers.<i>.<sub> = decoder linear weights, e61.WeightSets). Every other tensor (embeddings, norms,
GDN conv / A_log / dt_bias, in_proj_a / in_proj_b kept bf16, visual, mtp) is the original Qwen3.5-4B tensor.
usage: python vllm98ck.py <src M4B dir> <w4.safetensors> <out dir>"""
import json, os, shutil, sys, hashlib
import torch
from safetensors import safe_open
from safetensors.torch import save_file

src, w4p, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
for f in os.listdir(src):
    if not f.endswith('.safetensors') and f != 'model.safetensors.index.json': shutil.copy(f'{src}/{f}', f'{out}/{f}')
idx = json.load(open(f'{src}/model.safetensors.index.json'))['weight_map']
w4 = safe_open(w4p, 'pt', device='cpu'); wkeys = set(w4.keys())
# map model.layers.<i>.<sub> -> the checkpoint key of that linear's weight
pref = sorted({k.split('layers.')[0] for k in idx if '.layers.' in k and 'visual' not in k and 'mtp' not in k})
print('decoder prefixes', pref)
assert len(pref) == 1, pref
P = pref[0]                                        # e.g. 'model.language_model.'
shards = {}
for k, f in idx.items(): shards.setdefault(f, []).append(k)
used = set(); new_map = {}; stats = dict(replaced=0, kept=0)
for f, keys in sorted(shards.items()):
    t = {}
    with safe_open(f'{src}/{f}', 'pt', device='cpu') as h:
        for k in keys:
            x = h.get_tensor(k)
            if k.startswith(P + 'layers.') and k.endswith('.weight'):
                wk = 'model.' + k[len(P):-len('.weight')]
                if wk in wkeys:
                    y = w4.get_tensor(wk); assert y.shape == x.shape and y.dtype == x.dtype, (k, y.shape, x.shape, y.dtype)
                    x = y; used.add(wk); stats['replaced'] += 1
                else: stats['kept'] += 1
            else: stats['kept'] += 1
            t[k] = x.contiguous(); new_map[k] = f
    save_file(t, f'{out}/{f}', metadata={'format': 'pt'})
    print(f, len(t), flush=True)
miss = wkeys - used
assert not miss, sorted(miss)[:5]
json.dump(dict(metadata={}, weight_map=new_map), open(f'{out}/model.safetensors.index.json', 'w'), indent=1)
json.dump(dict(src=src, w4=w4p, w4_sha16_first16MiB=hashlib.sha256(open(w4p, 'rb').read(1 << 24)).hexdigest()[:16], **stats), open(f'{out}/e98_export.json', 'w'), indent=1)
print('done', stats)
