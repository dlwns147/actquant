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
assert int(os.environ.get('E170_DM', '0')) == 1, 'br184q needs E170_DM=1 (env184q.sh)'
sys.argv = [sys.argv[0]] + sys.argv[1:]
import br184b as B                      # module top: arms126.pre, engine98y, chunk169, engines, PureWrite patch (no engine built yet)
import d170
assert os.environ.get('E126_BP') == '0' and os.environ.get('E169_CHUNK') == '128'
d170.install()
import ls126


def step_ls_q(GS, s, j, qc, kc, vc, gc, bc, o, L, d, SS, l2, m, Hh, Hk, DK, DV, MM, NW, NWC, PER):
    mode = d['mode']
    GS.step(qc, kc, vc, gc, bc, o, L, d, SS, L.xcls, l2, m, Hh, Hk, DK, DV, MM, NW=NW, nw=NWC, per=PER, mode=mode, msel=1, **d170.kw(j, d))
    L32, d32 = ls126.lay32(L, d, mode.shape[0])
    GS.step(qc, kc, vc, gc, bc, o, L32, d32, SS, L32.xcls, l2, m, Hh, Hk, DK, DV, MM, NW=NW, nw=NWC, per=None, mode=mode, msel=0, qsh=0)
    d170.after(j)


ls126.step_ls = step_ls_q
_re = ls126.reencode
def _no_reencode(*a, **k): raise RuntimeError('br184q: reencode under quad would use the wrong dither phase (not supported)')
ls126.reencode = _no_reencode
if __name__ == '__main__': B.main()
