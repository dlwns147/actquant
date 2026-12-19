"""E-0160 p1: build code/cap/fq125.py = COPY of E-0128 code52/fq125.py + a capture hook (prompt-end pre-rounding states of real prompts, dumped to states/) and code/cap/run131.py (unmodified copy)."""
import shutil, os
R = '/SSD/actquant_rloop/E-0128/code52'; D = '/SSD/actquant_rloop/E-0160/code/cap'
os.makedirs(D, exist_ok=True); shutil.copy(f'{R}/fq125.py', f'{D}/fq125.py'); shutil.copy(f'{R}/run131.py', f'{D}/run131.py')
HOOK = '''

# ---- E-0160 capture hook (appended to a COPY): dump pre-rounding prompt-end states (rows with slot > 0), max 6 calls per layer, <= 4 rows per call
_CAP = dict(n={}, log=[])
_orig_ap = apply_prefill
def apply_prefill(ssm, idx, j, lens=None):
    ok = idx > 0
    nr = int(ok.sum())
    c = _CAP['n'].get(j, 0)
    if 0 < nr <= 4 and c < 6 and os.environ.get('E160_CAP'):
        rows = idx[ok].long(); os.makedirs(os.environ['E160_CAP'], exist_ok=True)
        torch.save(dict(layer=j, call=c, rows=nr, state=ssm[rows].clone().cpu()), f"{os.environ['E160_CAP']}/pre_L{j}_c{c}.pt")
        _CAP['n'][j] = c + 1
    return _orig_ap(ssm, idx, j, lens)
'''
open(f'{D}/fq125.py', 'a').write(HOOK)
import py_compile; py_compile.compile(f'{D}/fq125.py', doraise=True); print('built')
