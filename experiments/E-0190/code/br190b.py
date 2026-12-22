"""E-0190 stage 1 driver with the BDR control = br190.py (imported, not edited) + row action 'bdr' (row mode 4): from this write on the matrix re-encode of the row uses BDR's rounding rule
(replay190b layout 'BDR': s = a O, d = erase + rolled-in queue entry, eps_B = E190_EPS, quad kept at 2 bit). 'rsr' / 'rsrflip' work as in br190 and may stand in the same batch.
usage: br190b.py --spec job.json --out out.jsonl [--no-graph]     (env as br190.py; E190_EPS = 0.2, inf = deployed)"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import br190 as B9
import torch, numpy as np
import ls126, d170, gdn190b as G10
EPS = float(os.environ.get('E190_EPS', '0.2')); B9.KIND['bdr'] = G10.BDR; SD = [None]


def step_ls_bdr(GS, s, j, qc, kc, vc, gc, bc, o, L, d, SS, l2, m, Hh, Hk, DK, DV, MM, NW, NWC, PER):
    """br190.step_ls_rsr with the two BDR launches around the S-plan launch"""
    mode = d['mode']; G10.pre(L, d, kc, gc, bc, SD[0], mode, d170.TT, j, d170.DM, l2, Hk, MM)
    GS.step(qc, kc, vc, gc, bc, o, L, d, SS, L.xcls, l2, m, Hh, Hk, DK, DV, MM, NW=NW, nw=NWC, per=PER, mode=mode.clamp(max=1), msel=1, chk=True, **d170.kw(j, d))
    if RSR[0]: B9.G9.step(L, d, SS, torch.where(mode == G10.BDR, 1, mode), d170.TT, B9.S.ut[j], B9.S.st[j], B9.LAM, j, d170.DM)
    G10.post(L, d, SS, SD[0], mode, d170.TT, B9.S.st[j], EPS, j, d170.DM)
    L32, d32 = ls126.lay32(L, d, mode.shape[0])
    GS.step(qc, kc, vc, gc, bc, o, L32, d32, SS, L32.xcls, l2, m, Hh, Hk, DK, DV, MM, NW=NW, nw=NWC, per=None, mode=mode, msel=0, qsh=0)
    d170.after(j)


RSR = [True]; B9.step_ls_rsr = step_ls_bdr; _inst = B9.install


def install():
    _inst(); b0 = B9.EI.build

    def build(*a, **k):
        eng, ctx = b0(*a, **k); nl, m, H, _ = B9.S.st.shape; SD[0] = torch.zeros(2, m, H, 128, 128, device=eng.dev); print(f'[br190] BDR eps_B {EPS}, scratch {SD[0].numel() * 4 / 2 ** 20:.0f} MiB (not state)', flush=True); return eng, ctx
    B9.EI.build = build


B9.install = install
if __name__ == '__main__':
    import json
    arg = lambda n: sys.argv[sys.argv.index(n) + 1]; RSR[0] = any(a in ('rsr', 'rsrflip') for x in json.load(open(arg('--spec')))['rows'] for t in x.get('sched', []) for a in t[1])
    B9.main(); f = arg('--out') + '.rsr.npz'
    if os.path.exists(f): z = dict(np.load(f)); np.savez(f, **z, eps=EPS)
