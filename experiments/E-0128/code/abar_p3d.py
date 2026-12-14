"""E-0128 p3d model piece: per state head decay from weights. g = -exp(A_log) * softplus(a + dt_bias), abar = exp(g); a (input-dependent) set to 0 here
(proxy; the 2K pass in pieces_p3d.py replaces it by the measured mean). Output npz: A_log [24,32], dt_bias [24,32], abar0 [24,32]. CPU only."""
import json, sys, numpy as np, torch
from safetensors import safe_open
M = '/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B'; out = sys.argv[1]
idx = json.load(open(M + '/model.safetensors.index.json'))['weight_map']
lt = json.load(open(M + '/config.json')); lt = lt.get('text_config', lt)['layer_types']
lin = [i for i, t in enumerate(lt) if t == 'linear_attention']; assert len(lin) == 24
A, B = [], []
for i in lin:
    r = []
    for n in ('A_log', 'dt_bias'):
        k = [k for k in idx if k.endswith(f'layers.{i}.linear_attn.{n}')][0]
        with safe_open(f'{M}/{idx[k]}', 'pt') as f: r.append(f.get_tensor(k).float().numpy())
    A.append(r[0]); B.append(r[1])
A = np.stack(A); B = np.stack(B)
sp = np.log1p(np.exp(B)); ab = np.exp(-np.exp(A) * sp)
np.savez(out, A_log=A, dt_bias=B, abar0=ab, lin_layers=np.array(lin))
print(A.shape, 'abar0 min/median/max', ab.min(), np.median(ab), ab.max(), 'frac>0.999', (ab > .999).mean())
