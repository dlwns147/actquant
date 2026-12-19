"""E-0175: add DM = 5 (Weyl dither as published, arXiv 2609.39185: u = {o_{r,c} + t alpha}, 32-bit accumulator, encode floor(y' + u), plain decode) and DM = 6 (plain stochastic
rounding, iid counter-hash u, same encode, plain decode) to the E-0170-patched gdn126s (both copies in E-0175/eng).  Idempotent text patch on top of patch170.py.
DM 0/1/2 expressions unchanged (DM 1/2 decode branch is now `DM and DM < 5`, same behaviour).  Formulas: dithlib170.py section E-0175."""
import sys
X = sys.argv[1] if len(sys.argv) > 1 else '/SSD/actquant_rloop/E-0175/eng'
CA, CB, CL = round(0.7548776662 * 2 ** 32), round(0.5698402910 * 2 ** 32), round(0.1234567 * 2 ** 32)
def patch(path):
    s = open(path).read()
    if 'E-0175' in s: print('already', path); return
    def rep(a, b):
        nonlocal s
        assert s.count(a) == 1, (a, s.count(a)); s = s.replace(a, b)
    rep("    if DM == 1:\n        psi = _hash32",
        "    if DM == 5:      # E-0175: Weyl, key = ((layer*64 + head)*128 + i)*128 + j;  r = head*128 + i, c = j (see dithlib170.u_weyl)\n"
        "        R = key >> 7; lay = R >> 13\n"
        "        P = ((R & 8191) + 1) * %d + ((key & 127) + 1) * %d + lay * %d + t * 2654435769\n"
        "    elif DM == 1:\n        psi = _hash32" % (CA, CB, CL))
    rep("            if DM:      # E-0170: subtractive dither of the previous encode", "            if DM and DM < 5:      # E-0170: subtractive dither of the previous encode (E-0175: DM 5 / 6 decode plainly, x = s z)")
    rep("        z = tl.minimum(tl.maximum(2 * tl.floor((yy + 2 * dd) * 0.5) + 1, -3.0), 3.0)\n",
        "        if DM >= 5:      # E-0175 published rule: u = dd + 1/2 in [0,1), k = floor((y + 3)/2 + u), z = 2 k - 3 clamped to the grid\n"
        "            z = tl.minimum(tl.maximum(2 * tl.floor((yy + 3.0) * 0.5 + (dd + 0.5)) - 3.0, -3.0), 3.0)\n"
        "        else:\n"
        "            z = tl.minimum(tl.maximum(2 * tl.floor((yy + 2 * dd) * 0.5) + 1, -3.0), 3.0)\n")
    open(path, 'w').write(s); print('patched', path)
for p in (X + '/e126/gdn126s.py', X + '/code/w3/gdn126s.py'): patch(p)
