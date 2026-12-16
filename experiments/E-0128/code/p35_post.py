"""E-0128 p35 post (gs15, cwd E-0128, numpy+torch): unit cells -> JSD group costs per corpus + Eq. 8 costs per corpus -> p35/costs_p35.npz
 jsd_{w,m} [96,6] (widths 32,16,8,6,4,2; paired mean JSD(unit)-JSD(base) over the 32 sequences), jsd_se_*, eq8_{w,m} [768,6] (widths 2,4,6,8,16,32, calib119 cost)."""
import subprocess, json, numpy as np, torch
out = {}
for c in 'wm':
    subprocess.check_call(['python3', 'code/mkwin24.py', f'p35/cells_{c}', f'p35/traces_{"wiki" if c == "w" else "math"}.json', 'p9/uplans/units.json', f'p35/units_{c}'])
    subprocess.check_call(['python3', 'code/mkcosts9.py', f'p35/units_{c}_win.npz', 'p9/uplans/units.json', f'p35/costs9_{c}.npz'])
    z = np.load(f'p35/costs9_{c}.npz'); out[f'jsd_{c}'] = z['st'][0]; out[f'jsd_se_{c}'] = z['st_se'][0]; out[f'nvalid_{c}'] = z['n_valid']
    C = torch.load(f'p35/calib_{c}.pt', weights_only=False); out[f'eq8_{c}'] = C['cost'].numpy() if hasattr(C['cost'], 'numpy') else np.asarray(C['cost'])
np.savez('p35/costs_p35.npz', **out); print({k: v.shape for k, v in out.items()})
