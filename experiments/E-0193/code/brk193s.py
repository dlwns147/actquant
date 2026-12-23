"""brk193s.py: brk193 with another conversion of STORED 3-bit values to 2 bit; which values narrow and when is unchanged, bytes unchanged. E193_RQ =
pair: codes merged in pairs (0,1)(2,3)(4,5)(6,7), read at the middle of the pair (no push outward);
gain: the SAME 2-bit codes as brk193, only the group's stored scale divided by its own slope of new on old values, middle kept (removes the push alone, keeps every rounding choice).
Values written after the switch are untouched (2 bit from the exact window). Groups: K 128 tokens per channel, V 128 channels per token."""
import os, sys, torch
import brk193 as B, score98 as S8
import engine98f as EF
R = os.environ['E193_RQ']; assert R in ('pair', 'gain'); N = dict(n=0, sl0=0., sl1=0., er0=0., er1=0., off=0., bad=0)


def conv(x, ax):
    y = x.float().movedim(ax, -1); s = y.shape; assert s[-1] % 128 == 0, s; y = y.reshape(*s[:-1], -1, 128); lo, hi = y.amin(-1, keepdim=True), y.amax(-1, keepdim=True); d = (hi - lo) / 7; ok = d > 0; d = torch.where(ok, d, torch.ones_like(d))
    c = ((y - lo) / d); r = c.round(); N['off'] = max(N['off'], float((c - r).abs().max())); g2 = (r * 3 / 7).round() * 7 / 3; m = r.mean(-1, keepdim=True); q = r - m; sl = lambda z: (q * z).sum(-1, keepdim=True) / (q * q).sum(-1, keepdim=True).clamp_min(1e-9)
    if R == 'pair': z = (r / 2).floor() * 2 + .5
    else: mz = g2.mean(-1, keepdim=True); z = m + (g2 - mz) / sl(g2).clamp_min(.5)
    z = torch.where(ok, z, r); e = lambda z: float(((z - r) ** 2).sum() / (q * q).sum()); w = lambda z: float((q * z).sum() / (q * q).sum())
    N['n'] += 1; N['sl0'] += w(g2); N['sl1'] += w(z); N['er0'] += e(g2); N['er1'] += e(z)
    return (z * d + lo).reshape(s).movedim(-1, ax).to(x.dtype)


k0, v0 = S8._fqK, S8._fqV
S8._fqK = lambda x, w: conv(x, -2) if w == 2 else k0(x, w)
S8._fqV = lambda x, w: conv(x, -1) if w == 2 else v0(x, w)
p0 = EF.EngineF._pack_rows; CK = []


def pack(s, sl):
    """arena check on the first 32 layer switches: stored values after the switch against conv() of the values read before it"""
    W = []
    if len(CK) < 32:
        for r in range(EF.MF):
            if sl.items[r] is None or len(W) + len(CK) >= 32: continue
            n = int(sl.lens[r]); d0 = sl.done.get(r, 0)
            if s._target(n) <= d0: continue
            for i in s.att:
                st, un, cur = sl.rows[r][i]
                if S8.stage_of(n, un) > cur and d0: Ly = sl.cache.layers[i]; W.append((r, i, d0, conv(Ly.get(r, 'K', st[cur][0], st[cur][2], d0), -2).float(), conv(Ly.get(r, 'V', st[cur][1], st[cur][2], d0), -1).float()))
    p0(s, sl); f = lambda x, y: float((x - y).norm() / y.norm())
    for r, i, d0, K, V in W: st, _, cur = sl.rows[r][i]; Ly = sl.cache.layers[i]; CK.append((f(Ly.get(r, 'K', 2, st[cur][2], d0).float(), K), f(Ly.get(r, 'V', 2, st[cur][2], d0).float(), V)))


EF.EngineF._pack_rows = pack
if __name__ == '__main__':
    B.BR.main(); n = max(N['n'], 1); print(f"[brk193s] {R}: {N['n']} conversions; slope on the stored values: old way {N['sl0']/n:.3f}, this {N['sl1']/n:.3f}; squared error {N['er0']/n:.3f} -> {N['er1']/n:.3f}; stored values off the 3-bit grid by at most {N['off']:.3f} step", flush=True); kw, vw = max(x[0] for x in CK), max(x[1] for x in CK); print(f"[brk193s] arena check {len(CK)} switches: worst K {kw:.2e} V {vw:.2e}", 'PASS' if len(CK) >= 32 and max(kw, vw) < .02 and N['off'] < .25 else 'FAIL', flush=True)
