"""E-0173: add DM = 3 (SR-q: stochastic rounding on the 2-bit grid with quad's hash, plain decode) and DM = 4 (B2: quad encode, plain decode s z) to the E-0170-patched gdn126s (both copies in E-0173/eng).
Idempotent text patch.  DM 0/1/2 expressions are unchanged (DM 1/2 decode branch is now `DM and DM < 3`, same behaviour)."""
import sys
X = sys.argv[1] if len(sys.argv) > 1 else '/SSD/actquant_rloop/E-0173/eng'
def patch(path):
    s = open(path).read()
    if 'E-0173' in s: print('already', path); return
    def rep(a, b):
        nonlocal s
        assert s.count(a) == 1, (a, s.count(a)); s = s.replace(a, b)
    rep("    if DM == 1:\n        psi = _hash32", "    if DM != 2:      # E-0173: DM 1 quad, 3 SR-q, 4 B2 all use quad's P_t\n        psi = _hash32")
    rep("            if DM:      # E-0170: subtractive dither of the previous encode", "            if DM and DM < 3:      # E-0170: subtractive dither of the previous encode (E-0173: DM 3 / 4 decode plainly, x = s z)")
    rep("        z = tl.minimum(tl.maximum(2 * tl.floor((yy + 2 * dd) * 0.5) + 1, -3.0), 3.0)\n",
        "        if DM == 3:      # E-0173 SR-q: y clamped to [-3, 3], lower level l, round up with probability r = (y - l)/2 against u = d + 1/2 (exact)\n"
        "            yy = tl.minimum(tl.maximum(yy, -3.0), 3.0)\n"
        "            ll = tl.minimum(2 * tl.floor((yy + 3.0) * 0.5) - 3.0, 1.0)\n"
        "            z = tl.where((dd + 0.5) < (yy - ll) * 0.5, ll + 2.0, ll)\n"
        "        else:\n"
        "            z = tl.minimum(tl.maximum(2 * tl.floor((yy + 2 * dd) * 0.5) + 1, -3.0), 3.0)\n")
    open(path, 'w').write(s); print('patched', path)
for p in (X + '/e126/gdn126s.py', X + '/code/w3/gdn126s.py'): patch(p)
