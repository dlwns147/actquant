"""E-0190 stage 1 driver = E-0187/code/br185.py (imported, not edited) + two row actions, usable in br185 specs as sched = [[t, ['rsr']]]:
  rsr       from this write on the matrix re-encode of the row uses read-shaped rounding (RSR-W, r = 8, lam = E190_LAM, table E190_TAB)
  rsrflip   control: the same rule with the FLIP sign diagonal (D W D)
Both act on all GDN layers and need a row in the deployed codec state (mode 1). Row modes: 0 fp32, 1 deployed (HX), 2 rsr, 3 rsrflip. Fires as every br185 action: before the step that reads
token t - 1, so the first write that differs is the first one that stopq (ST) would make exact.
Step (replaces br184q.step_ls_q, only when the spec has such a row): the S-plan launch runs modes >= 1 (mode clamped to 1, CHK = 1: om also written to the scratch X, codes / output unchanged),
then gdn190r re-chooses the codes of the rows with mode >= 2 in place; the fp32 launch and the count TT as before. Works in graph mode: the mode tensors change in place, tables are loaded before
the capture. A row that has ended goes back to mode 1 (idle rows then cost nothing extra).
Per row, OUT.rsr.npz: writes, share of codes changed, sum e0^2 / sum e^2 per (layer, head).
usage: br190.py --spec job.json --out out.jsonl [--no-graph]     (env: env187.sh; E93_MF = rows; E190_LAM = 32; E190_TAB)"""
import os, sys, json
D0 = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [D0, os.path.join(D0, '..', 'codeq')]
import br185 as BR
import torch, numpy as np
import ls126, d170, gdn126s as GS0, gdn190r as G9
import engine98i as EI

LAM = float(os.environ.get('E190_LAM', '32')); TAB = os.environ.get('E190_TAB', '/SSD/actquant_rloop/E-0190/out/basis_all/rsr_table_all.npz'); KIND = dict(rsr=2, rsrflip=3)
assert d170.DM == 1, 'quad codec only'


class State:
    ut = st = eng = None; active = {}; writes = {}; done = {}; kind = {}


S = State()


def step_ls_rsr(GS, s, j, qc, kc, vc, gc, bc, o, L, d, SS, l2, m, Hh, Hk, DK, DV, MM, NW, NWC, PER):
    """br184q.step_ls_q with the RSR post-pass between the two launches"""
    mode = d['mode']
    GS.step(qc, kc, vc, gc, bc, o, L, d, SS, L.xcls, l2, m, Hh, Hk, DK, DV, MM, NW=NW, nw=NWC, per=PER, mode=mode.clamp(max=1), msel=1, chk=True, **d170.kw(j, d))
    G9.step(L, d, SS, mode, d170.TT, S.ut[j], S.st[j], LAM, j, d170.DM)
    L32, d32 = ls126.lay32(L, d, mode.shape[0])
    GS.step(qc, kc, vc, gc, bc, o, L32, d32, SS, L32.xcls, l2, m, Hh, Hk, DK, DV, MM, NW=NW, nw=NWC, per=None, mode=mode, msel=0, qsh=0)
    d170.after(j)


def retire(r, stA):
    S.done[r] = S.st[:, r].cpu().numpy(); S.active.pop(r)
    for d in stA.values(): d['mode'][r] = 1


_apply = BR.apply185


def apply190(eng, sl, todo, rid2row, hook):
    mine = [(r, a) for r, a in todo if any(x.split('@')[0] in KIND for x in a)]; rest = [(r, a) for r, a in todo if (r, a) not in mine]
    if rest: _apply(eng, sl, rest, rid2row, hook)
    stA = sl.state['S']
    for r, a in mine:
        assert len(a) == 1 and a[0] in KIND, ('rsr / rsrflip must be the only action of its time, on all layers', a); assert all(int(d['mode'][r]) == 1 for d in stA.values()), ('row is not in the codec state', r)
        for d in stA.values(): d['mode'][r] = KIND[a[0]]
        S.st[:, r] = 0; S.active[r] = stA; S.writes[r] = 0; S.kind[r] = a[0]; print(f'[br190] row {r}: {a[0]} from token {len(sl.items[r]["_gen"])}', flush=True)
    torch.cuda.synchronize()


def install():
    ls126.step_ls = step_ls_rsr; BR.apply185 = apply190; b0 = EI.build

    def build(*a, **k):
        eng, ctx = b0(*a, **k); lay = eng.state_store.lay; nl = len(lay); H = lay[0].H; z = np.load(TAB); T = torch.tensor(z['UT']); assert T.shape == (2, nl, H, 128, 9) and list(z['kinds']) == ['RSR-W', 'FLIP'], T.shape
        S.ut = [T[:, j].contiguous().to(eng.dev) for j in range(nl)]; S.st = torch.zeros(nl, BR.EF.MF, H, 3, device=eng.dev); S.eng = eng; st0 = eng.step
        print(f'[br190] table {TAB}: {len(z["fit_rids"])} histories, {T.numel() * 4 / 2 ** 20:.1f} MiB shared by all rows, lam {LAM}', flush=True)

        def step(sl, toks, m=None):
            for r in [r for r in S.active if sl.items[r] is None]: retire(r, S.active[r])
            for r in S.active: S.writes[r] += 1
            return st0(sl, toks, m)
        eng.step = step; return eng, ctx
    EI.build = build


def main():
    arg = lambda n: sys.argv[sys.argv.index(n) + 1]; rows = json.load(open(arg('--spec')))['rows']; on = any(a.split('@')[0] in KIND for x in rows for ac in [t[1] for t in x.get('sched', [])] + [x.get('actions') or []] for a in ac)
    assert not (on and any(x.get('arm') or x.get('probe') or x.get('record') is not None for x in rows)), 'hook rows replace the state step: not with rsr'
    if on: install()
    BR.main()
    if not on: return
    for r in list(S.active): retire(r, S.active[r])
    k = sorted(S.done); st = np.stack([S.done[r] for r in k]); w = np.array([S.writes[r] for r in k]); np.savez(arg('--out') + '.rsr.npz', rids=np.array([rows[r]['rid'] for r in k]), kind=np.array([S.kind[r] for r in k]), writes=w, st=st, lam=LAM, table=TAB)
    for n in KIND:
        i = np.array([S.kind[r] == n for r in k]);
        if i.any(): print(f'[br190] {n}: {i.sum()} rows, {w[i].sum()} writes, codes changed {(st[i][..., 0].sum((1, 2)) / (w[i] * st.shape[1] * st.shape[2])).mean():.4f}, error energy x {st[i][..., 2].sum() / max(st[i][..., 1].sum(), 1e-30):.3f}', flush=True)


if __name__ == '__main__': main()
