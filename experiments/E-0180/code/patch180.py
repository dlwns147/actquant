"""E-0180: add DM = 7 (weylsd = DM 5 encoder and phase VERBATIM, subtractive reconstruction as quad) to the E-0175-patched gdn126s (both copies) and the torch/glue side.
Changes only: _dith phase branch (DM 7 uses the DM 5 Weyl phase), _dec subtractive branch (DM 7 subtracts), glue/torch dispatch.  The encode branch is `if DM >= 5` and is NOT touched
(DM 7 takes the DM 5 expression: z = 2 floor((y + 3) * 0.5 + (dd + 0.5)) - 3, clamped).  Idempotent.  usage: patch180.py [X=/SSD/actquant_rloop/E-0180]"""
import sys
X = sys.argv[1] if len(sys.argv) > 1 else '/SSD/actquant_rloop/E-0180'
def edit(path, pairs, mark):
    s = open(path).read()
    if mark in s: print('already', path); return
    for a, b in pairs:
        assert s.count(a) == 1, (path, a, s.count(a)); s = s.replace(a, b)
    open(path, 'w').write(s); print('patched', path)
for p in (X + '/eng/e126/gdn126s.py', X + '/eng/code/w3/gdn126s.py'):
    edit(p, [("    if DM == 5:      # E-0175: Weyl,", "    if DM == 5 or DM == 7:      # E-0175: Weyl (E-0180: DM 7 = same phase, subtractive decode),"),
             ("            if DM and DM < 5:      # E-0170:", "            if DM and (DM < 5 or DM == 7):      # E-0180: DM 7 subtracts; E-0170:")], 'E-0180')
edit(X + '/code/dithlib170.py', [
    ("    return s * (z - 2 * d).clamp(-3, 3) if DM in (1, 2) else s * z", "    return s * (z - 2 * d).clamp(-3, 3) if DM in (1, 2, 7) else s * z      # E-0180: DM 7 (weylsd) subtracts"),
    ("    z = z_uni(U, s, d + 0.5) if DM in (5, 6) else z_sub(U, s, d)", "    z = z_uni(U, s, d + 0.5) if DM in (5, 6, 7) else z_sub(U, s, d)      # E-0180: DM 7 uses the DM 5 encoder")], 'E-0180')
edit(X + '/code/d170.py', [("    if DM == 5: return D.u_weyl(t, key) - 0.5", "    if DM in (5, 7): return D.u_weyl(t, key) - 0.5      # E-0180: DM 7 = weylsd, same phase")], 'E-0180')
