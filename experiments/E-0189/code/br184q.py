"""E-0184 br184q = br184b under the quad codec (E-0180 env170_quad.sh, E170_DM = 1), for Exp 3 (B2T / HX1017 plans of E-0183).
Composition fixes (ls126 was written before the dither glue):
 (1) d170.install() before the engine is built (as run170.py), so prefill encodes, join counters (TT) and the 2-bit dither phases exist;
 (2) ls126.step_ls passes d170.kw(j, d) to the S-plan (msel = 1) launch and calls d170.after(j), so mode-1 rows are encoded with the quad phase of
     their own encode count and the shared count advances once per step exactly as on the plain path (engine98y non-LS branch).
Limits: F rows (no piece quantisation) break d170's prefill encode-count assertion -> Q rows only; reencode (fit_codes on the f32 slab) would use the
 prefill-time phase, not the row's TT -> not used (rescue arms only: stopq / stopq@layers).
Parity check (required before use): E126_LS=0 (plain quad engine) vs LS on with every row in mode 1 must be bitwise equal at the same MF.
usage: as br184.py (env: env184q.sh)"""
import os, sys
assert int(os.environ.get('E170_DM', '0')) in (0, 1)   # E-0189: 0 = nearest (published codec), 1 = quad
sys.argv = [sys.argv[0]] + sys.argv[1:]
import br184b as B                      # module top: arms126.pre, engine98y, chunk169, engines, PureWrite patch (no engine built yet)
import d170
assert os.environ.get('E126_BP') == '0' and os.environ.get('E169_CHUNK') == '128'
d170.install()
import ls126, torch, engine98y


def step_ls_q(GS, s, j, qc, kc, vc, gc, bc, o, L, d, SS, l2, m, Hh, Hk, DK, DV, MM, NW, NWC, PER):
    mode = d['mode']
    GS.step(qc, kc, vc, gc, bc, o, L, d, SS, L.xcls, l2, m, Hh, Hk, DK, DV, MM, NW=NW, nw=NWC, per=PER, mode=mode, msel=1, **d170.kw(j, d))
    L32, d32 = ls126.lay32(L, d, mode.shape[0])
    GS.step(qc, kc, vc, gc, bc, o, L32, d32, SS, L32.xcls, l2, m, Hh, Hk, DK, DV, MM, NW=NW, nw=NWC, per=None, mode=mode, msel=0, qsh=0)
    d170.after(j)


ls126.step_ls = step_ls_q

# (3) stopq / eff_from / f32_from read the stored state in torch (br184b.eff_state -> engine98y._dec_torch), which decodes width-2 codes as plain
#     nearest levels; under quad the stored codes are SUBTRACTIVELY dithered, so the true reconstruction subtracts the dither of the row's phase
#     (stored codes were written with phase TT - 1; d170._dec_codes is the oracle decode). Without this, every stopped 2-bit head starts from a
#     state carrying a one-shot dither-sized error (bug found 2026-12-21 by the mode-0 / Rall < RJ investigation). E184_QDEC=0 restores the old decode.
QDEC = int(os.environ.get('E184_QDEC', '1'))
_eff0 = B.eff_state


def eff_state_q(ss, d, j, rows):
    out = _eff0(ss, d, j, rows)
    if not QDEC or d170.TT is None: return out
    L = ss.lay[j]; ia = torch.as_tensor(rows, dtype=torch.long, device=ss.dev)
    tl_ = [int(d170.TT[r]) - 1 for r in rows]; sd_ = [int(d170.SB[r]) for r in rows]
    plain = engine98y._dec_torch(L, d, ia)                                  # what _eff0 used for O (the PW queue terms are kept)
    for h, (b, co, ao, nb, na) in enumerate(L.heads):
        if b == 2: out[:, h] += d170._dec_codes(L, d, ia, h, tl_, sd_, j)[0] - plain[h]
    return out


B.eff_state = eff_state_q
_re = ls126.reencode
def _no_reencode(*a, **k): raise RuntimeError('br184q: reencode under quad would use the wrong dither phase (not supported)')
ls126.reencode = _no_reencode
if __name__ == '__main__': B.main()
