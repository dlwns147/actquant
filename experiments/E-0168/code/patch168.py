"""E-0168 p2: build the quotient-arithmetic variant of the E-0163 engine copy in /SSD/actquant_rloop/E-0168/eng.
1. gdn126s.per_from: E168_QUOT=1 -> every class kernel runs with FD=0, DX=0 (IEEE quotient tl.div_rn, as the frozen reference), RC off (pass 2 reads stored tile);
2. engine98y: E168_REFFIT=1 -> the prompt-end encode (statecodecs.fit_codes, torch fit T) is replaced by ref163.fit_parts (the repository Triton fit P, the reference's own).
Idempotent. Both gdn126s copies (eng/e126, eng/code/w3) are patched."""
import re, shutil
X = '/SSD/actquant_rloop/E-0168/eng'
for f in (X + '/e126/gdn126s.py', X + '/code/w3/gdn126s.py'):
    s = open(f).read()
    if 'E168_QUOT' in s: continue
    old = '''    return {int(c): dict(dict(VARS[v], nw=int(n)), **({"rc": 0} if _os.environ.get("E163_RC0") == "1" and VARS[v].get("rc") else {})) for c, (v, n) in auto.items()}'''
    new = '''    per = {int(c): dict(dict(VARS[v], nw=int(n)), **({"rc": 0} if _os.environ.get("E163_RC0") == "1" and VARS[v].get("rc") else {})) for c, (v, n) in auto.items()}
    if _os.environ.get("E168_QUOT") == "1":      # E-0168: reference arithmetic (IEEE quotients) in the state codec; speed variants that change codes are OFF
        for c in per: per[c] = dict(per[c], fd=0, dx=0)
    return per'''
    assert old in s; open(f, 'w').write(s.replace(old, new))
f = X + '/e126/engine98y.py'
s = open(f).read()
if 'E168_REFFIT' not in s or 'fitref168' not in s:
    old = 'C.fit_codes = fit_codes32\n'
    new = '''C.fit_codes = fit_codes32
if os.environ.get('E168_REFFIT') == '1':      # E-0168: prompt-end encode = the frozen reference's own Triton fit (fitref168 -> ref163.fit_parts), not the torch fit of E-0067
    from fitref168 import fit_codes_ref
    C.fit_codes = fit_codes_ref
'''
    assert old in s; open(f, 'w').write(s.replace(old, new, 1))
shutil.copy('/SSD/actquant_rloop/E-0168/code/ref163.py', X + '/code/ref163.py'); shutil.copy('/SSD/actquant_rloop/E-0168/code/fitref168.py', X + '/code/fitref168.py')
print('patched')
# 3. engine98y._oracle: with E168_REFFIT the codes oracle's reference fit is the frozen reference's fit (C.fit_codes = fitref168), not the captured torch fit _fit0
f = X + '/e126/engine98y.py'
s = open(f).read()
if 'E168_ORC' not in s:
    old = "ref, z, r_full, c, integer = _fit0(X[:, hq], bits[hq], L.w[hq], 32, None)"
    new = "ref, z, r_full, c, integer = (C.fit_codes if os.environ.get('E168_REFFIT') == '1' else _fit0)(X[:, hq], bits[hq], L.w[hq], 32, None)   # E168_ORC"
    assert old in s; open(f, 'w').write(s.replace(old, new, 1))
print('patched oracle')
