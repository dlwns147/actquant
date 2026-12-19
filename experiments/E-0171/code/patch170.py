"""E-0170: add the subtractive-dither modes (DM = 1 quad, 2 iid) to the 2-bit class of gdn126s._sts. Idempotent text patch of both copies in E-0170/eng.
DM = 0 leaves every original expression in place (the new code is behind constexpr branches), so the switch off is the original kernel.
Phase formulas: dithlib170.py docstring."""
import sys
X = '/SSD/actquant_rloop/E-0171/eng'
HELP = '''
@triton.jit
def _hash32(x):
    """lowbias32 on uint32 (E-0170 dithlib170.H)"""
    x = x.to(tl.uint32)
    x = x ^ (x >> 16); x = x * 2146121005
    x = x ^ (x >> 15); x = x * 2221713035
    x = x ^ (x >> 16)
    return x


@triton.jit
def _dith(DM: tl.constexpr, t, seedv, key):
    """dither d in [-1/2, 1/2) for encode count t (uint32 scalar), key uint32 [K, CB] (E-0170 dithlib170): DM 1 = quad, 2 = iid"""
    if DM == 1:
        psi = _hash32(_hash32(key) ^ 2769747969)
        P = (t * t) * 2654435769 + t * psi
    else:
        s = _hash32(seedv ^ _hash32(t + 19088743))
        P = _hash32(key ^ s)
    return (P >> 8).to(tl.float32) * 5.9604644775390625e-08 - 0.5

'''
def patch(path):
    s = open(path).read()
    if '_dith(' in s: print('already', path); return
    def rep(a, b, cnt=1):
        nonlocal s
        assert s.count(a) == cnt, (a, s.count(a)); s = s.replace(a, b)
    rep("@triton.jit\ndef _unpack(", HELP + "\n@triton.jit\ndef _unpack(")
    # decode
    rep("def _dec(CODES, C32, AUX, cbase, abase, kk, cc_, cb, K: tl.constexpr, V: tl.constexpr, CB: tl.constexpr, BC: tl.constexpr, WP: tl.constexpr):",
        "def _dec(CODES, C32, AUX, cbase, abase, kk, cc_, cb, K: tl.constexpr, V: tl.constexpr, CB: tl.constexpr, BC: tl.constexpr, WP: tl.constexpr, DM: tl.constexpr = 0, tp=0, seedv=0, kbase=0):")
    rep("            x = (rr * ccv[None, :]) * z\n        else:",
        "            if DM:      # E-0170: subtractive dither of the previous encode (count tp): x = s clamp(z - 2 d, -3, 3)\n"
        "                key = ((kbase + kk[:, None]) * 128 + cc_[None, :]).to(tl.uint32)\n"
        "                dd = _dith(DM, tp, seedv, key)\n"
        "                x = (rr * ccv[None, :]) * tl.minimum(tl.maximum(z - 2 * dd, -3.0), 3.0)\n"
        "            else:\n"
        "                x = (rr * ccv[None, :]) * z\n        else:")
    # encode
    rep("         FD: tl.constexpr, DX: tl.constexpr, WP: tl.constexpr, RC: tl.constexpr):\n    \"\"\"gdn126._enc_d",
        "         FD: tl.constexpr, DX: tl.constexpr, WP: tl.constexpr, RC: tl.constexpr, DM: tl.constexpr = 0, te=0, seedv=0, kbase=0):\n    \"\"\"gdn126._enc_d")
    rep("    z = _codes_c(_div(y0, c[None, :], tl.div_rn(1.0, c)[None, :], DX, FD), BC, qmax)\n    if BC == 2:\n        off = ((z + 3.0) * 0.5).to(tl.int32)",
        "    if DM and BC == 2:      # E-0170: dithered level of y = x / (rr c) (0 where the step is 0): nearest of {-3, -1, 1, 3} to y + 2 d\n"
        "        key = ((kbase + kk[:, None]) * 128 + cc_[None, :]).to(tl.uint32)\n"
        "        dd = _dith(DM, te, seedv, key)\n"
        "        sst = rr * c[None, :]\n"
        "        yy = tl.where(sst != 0, tl.div_rn(x, sst), 0.0)\n"
        "        z = tl.minimum(tl.maximum(2 * tl.floor((yy + 2 * dd) * 0.5) + 1, -3.0), 3.0)\n"
        "    else:\n"
        "        z = _codes_c(_div(y0, c[None, :], tl.div_rn(1.0, c)[None, :], DX, FD), BC, qmax)\n"
        "    if BC == 2:\n        off = ((z + 3.0) * 0.5).to(tl.int32)")
    # _sts signature
    rep("MSEL: tl.constexpr = -1, SP: tl.constexpr = 0):\n    i = tl.program_id(0)",
        "MSEL: tl.constexpr = -1, SP: tl.constexpr = 0, DM: tl.constexpr = 0, TT=None, SB=None, LY=0):\n    i = tl.program_id(0)")
    rep("    NBK = V // CB\n    if MSEL >= 0:",
        "    NBK = V // CB\n    if DM:      # E-0170: encode count of this row (uint32), previous count for the decode, sequence seed, key base (layer, head)\n"
        "        te = tl.load(TT + r).to(tl.uint32); tp = te - 1; seedv = tl.load(SB + r).to(tl.uint32); kbase = ((LY * 64 + h) * 128).to(tl.uint32)\n"
        "    else:\n        te = 0; tp = 0; seedv = 0; kbase = 0\n    if MSEL >= 0:")
    rep("            x = _dec(CODES, C32, AUX, cbase, abase, kk, cc_, cb, K, V, CB, BC, WP)\n            v_ = tl.load(Vp + pid * V + cc_).to(tl.float32)\n            Vb",
        "            x = _dec(CODES, C32, AUX, cbase, abase, kk, cc_, cb, K, V, CB, BC, WP, DM if BC == 2 else 0, tp, seedv, kbase)\n            v_ = tl.load(Vp + pid * V + cc_).to(tl.float32)\n            Vb")
    rep("_enc(om, tl.load(Wt + h * K + kk), om, CODES, C32, AUX, cbase, abase, kk, cc_, cb, K, V, CB, BC, FD, DX, WP, 0)",
        "_enc(om, tl.load(Wt + h * K + kk), om, CODES, C32, AUX, cbase, abase, kk, cc_, cb, K, V, CB, BC, FD, DX, WP, 0, DM, te, seedv, kbase)")
    # step(): new kwargs
    rep("per=None, mode=None, msel=-1, qsh=1, sp=0):\n    \"\"\"one GDN layer call", "per=None, mode=None, msel=-1, qsh=1, sp=0, dm=0, tt=None, sb=None, ly=0):\n    \"\"\"one GDN layer call")
    rep("RC=z.get('rc', 0), MSEL=msel, QSH=qsh, SP=int(bool(z.get('sp', 0)) and c in (3, 4, 6, 8)), num_warps=w_, enable_fp_fusion=False)",
        "RC=z.get('rc', 0), MSEL=msel, QSH=qsh, SP=int(bool(z.get('sp', 0)) and c in (3, 4, 6, 8)), DM=(dm if c == 2 else 0), TT=tt, SB=sb, LY=ly, num_warps=w_, enable_fp_fusion=False)")
    rep("RC=rc, MSEL=msel, QSH=qsh, SP=int(bool(sp) and c in (3, 4, 6, 8)), num_warps=w_, enable_fp_fusion=False)",
        "RC=rc, MSEL=msel, QSH=qsh, SP=int(bool(sp) and c in (3, 4, 6, 8)), DM=(dm if c == 2 else 0), TT=tt, SB=sb, LY=ly, num_warps=w_, enable_fp_fusion=False)")
    open(path, 'w').write(s); print('patched', path)
for p in (X + '/e126/gdn126s.py', X + '/code/w3/gdn126s.py'): patch(p)

# ---- part 2: engine98y (copy) calls the dither glue; d170 returns {} when E170_DM = 0
def patch_engine(path):
    s = open(path).read()
    if 'd170' in s: print('already', path); return
    a = "GS.step(qc, kc, vc, gc, bc, o, L, d, SS, L.xcls, l2, m, Hh, Hk, DK, DV, SF.M_PW, NW=NW, chk=chk, fq=FQ, fd=FD, dx=DX, wp=WP, rc=RC, nw=NWC, per=PER)"
    assert s.count(a) == 1
    s = s.replace(a, a[:-1] + ", **d170.kw(j, d))\n            d170.after(j)")
    s = s.replace("import gen98 as G98\n", "import gen98 as G98\nimport d170          # E-0170: subtractive-dither glue (no-op with E170_DM = 0)\n", 1)
    open(path, 'w').write(s); print('patched', path)
patch_engine(X + '/e126/engine98y.py')
