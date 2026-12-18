"""E-0156 p3 step 2: build code_p3/stepchk/fq125.py = a COPY of E-0128 code52/fq125.py (the scored path's module, left untouched) with a check hook appended.
STEP_CHECK=1: the engine's prompt-end rounding (MODE 0: GGA/STEP fit of the state, empty PW queue) is compared with statequant.step_quant.fit on the real pre-rounding state."""
import shutil, os
src = '/SSD/actquant_rloop/E-0128/code52/fq125.py'; dst = '/SSD/actquant_rloop/E-0156/code_p3/stepchk/fq125.py'
os.makedirs(os.path.dirname(dst), exist_ok=True); shutil.copy(src, dst)
HOOK = '''

# ---- E-0156 p3 step 2 check hook (appended to a COPY of E-0128 code52/fq125.py)
CHK = dict(acc={})
def chk_codec(pre, post, bits, w):
    """pre / post [R, H, V, K] engine layout. Accumulates per width: heads, max relative error (max |d| / max |ref| per head), heads not bit-equal."""
    from statequant.step_quant import fit
    ref = fit(pre.transpose(-1, -2).contiguous(), bits.to(pre.device), w.to(pre.device)).transpose(-1, -2)
    R, H = ref.shape[:2]
    d = (post - ref).abs().reshape(R, H, -1).amax(-1); m = ref.abs().reshape(R, H, -1).amax(-1).clamp_min(1e-30); rel = d / m
    for b in sorted(set(bits.tolist())):
        sel = (bits == b).to(pre.device)
        if not bool(sel.any()): continue
        c = CHK['acc'].setdefault(int(b), dict(heads=0, max_rel=0.0, unequal_heads=0, max_abs=0.0, frac_elems_unequal_max=0.0))
        r = rel[:, sel]; dd = d[:, sel]
        c['heads'] += r.numel(); c['max_rel'] = max(c['max_rel'], float(r.max())); c['max_abs'] = max(c['max_abs'], float(dd.max())); c['unequal_heads'] += int((dd > 0).sum())
        ne = (post[:, sel] != ref[:, sel]).float().mean((-1, -2)); c['frac_elems_unequal_max'] = max(c['frac_elems_unequal_max'], float(ne.max()))
_orig_ap = apply_prefill
def apply_prefill(ssm, idx, j, lens=None):
    if os.environ.get('STEP_CHECK') != '1': return _orig_ap(ssm, idx, j, lens)
    rows = idx[idx > 0].long(); pre = ssm[rows].clone()
    _orig_ap(ssm, idx, j, lens)
    if rows.numel():
        bits, w = S['plan'][j]; chk_codec(pre, ssm[rows], bits, w)
import atexit, json as _json
atexit.register(lambda: print('[fq125chk] STEP_CHECK engine prompt-end rounding vs statequant.step_quant.fit on real states:', _json.dumps(CHK['acc']), flush=True) if CHK['acc'] else None)
'''
open(dst, 'a').write(HOOK)
shutil.copy('/SSD/actquant_rloop/E-0128/code52/run131.py', os.path.dirname(dst) + '/run131.py')   # unmodified copy: python puts the script's own directory first on sys.path, so the hooked fq125 is found only next to the script
import py_compile; py_compile.compile(dst, doraise=True); print('built', dst)
