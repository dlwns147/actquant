"""fillr300.py (step 300, the KV-only rivals): the FILL write rule under PM-KVQ on a FIXED state (joint184.py arm N: plain 8 bit; joint214.py arm H: GGA + PW widths, mean 5), no width steps.
Why a module of its own: these drivers run the engine's earlier state step (joint166.py's step_near: nearest rounding, FP8 queue of 8 writes, no dither, no write correction), not kern207 / kern300's launcher.
wrap() gives a step that takes the place of step_near: the coded rows' write goes to kern300's kernels with their codec (dm = 0: no dither; lam = 0: the dither-aware RSR does nothing; the correction is zero in that text), so a fold
is ONE nearest encode on their scales (test300r.py holds it against their own kernel); the fp32-phase launch is step_near's, unchanged. Ring as fill300.py / kern300.py (the queue's charged bytes), pending counts 1 B a head.
Charged: mk300r.py lowers every row's cap by 3,840 B, the same as ours (their codec has no dither and needs no phase counter: the counter is charged alike and not used).
The row's write count is kept here (their driver has none without dither); a slot with a new row starts with 0 writes and empty slots"""
import types
import numpy as np, torch
import kern300, kern207

ST = {}      # 'ring': per layer dicts, 'tt' writes of a row, scratch
CNT = 768 * 5


def ring(nl, m, H, dev):
    """the ring and counters of fill300.init, and the scratch of the launches"""
    assert not torch.cuda.is_current_stream_capturing(), 'the ring would be allocated inside a captured graph'
    z = lambda *s, t=torch.float32: torch.zeros(*s, dtype=t, device=dev)
    tb = z(m, H, 128, 128)
    F = [dict(fk=z(m * 8 * (H // 2) * 128, t=torch.bfloat16), fv=z(m, 8, H, 128, t=torch.uint8), fvs=z(m, 8, H, t=torch.float16), fg=z(m, 8, H), fb=z(m, 8, H, t=torch.bfloat16),
              fn=z(m, H, t=torch.uint8), push=z(m, H, t=torch.int32), ph=torch.full((m, H), -1, dtype=torch.int32, device=dev), fc=z(m, H, t=torch.int32), tb=tb) for _ in range(nl)]
    ST.update(F=F, m=m, H=H, tt=z(m, t=torch.int32), S=z(m, H, 11, 128), Y=z(1), at=torch.zeros((m, H), dtype=torch.int8, device=dev), co=z(H, 3), kq=z(m * H, t=torch.int32),
              cs=[z(m, H, 5) for _ in range(nl)], st=[z(m, H, 3) for _ in range(nl)], ut=z(2, H, 128, 9))


def write(j, L, d, inp, o, mode, PER, l2, Hk):
    """one write of layer j in every row that holds coded state (mode >= 1); o is filled for those rows"""
    if 'F' not in ST: ring(ST['NL'], mode.shape[0], L.H, mode.device)
    A = ST; assert mode.shape[0] == A['m'] and L.H == A['H'] and mode.dim() == 1
    r = kern300.launches(L, d, inp, o, A['S'], A['Y'], mode, A['at'], 0, A['tt'], j, A['co'], A['cs'][j], 1.0, 0.0, A['ut'], A['st'][j], 0.0, 0, PER, l2, Hk, 8, False, A['kq'], A['F'][j], None, None, 128, 128)
    for f, g, a, k in r: f[g](*a, **k)


def reset(sl):
    """slots that took a new row: no write yet, nothing pending (in place: the captured graph holds these tensors)"""
    if 'F' not in ST: return
    rid = ST.setdefault('rid', [None] * ST['m'])
    for r, it in enumerate(sl.items):
        if it is None or it['x']['rid'] == rid[r]: continue
        rid[r] = it['x']['rid']; ST['tt'][r] = 0
        for F in ST['F']: F['fn'][r] = 0; F['ph'][r] = -1
        ST['new'] = ST.get('new', 0) + 1


def wrap(BN, C, d170, SPEC, rows, step_near):
    """BN = the driver's engine module; -> the step in the place of step_near. Also wraps the engine build: ring before the first decode step, a new row resets its slot"""
    assert SPEC['codec'] == 'nearest' and all(x['meta'].get('wr') == 'fill' and x['meta']['j'] == 'PMK' for x in rows), 'the rival module: every row under fill'
    ST.clear(); ST['NL'] = 24
    b0 = BN.EI.build

    def build(*a, **k):
        eng, ctx = b0(*a, **k); st = eng.step

        def step(sl, toks, m=None):
            if 'F' not in ST: ring(ST['NL'], len(sl.items), 32, eng.dev)
            reset(sl)
            return st(sl, toks, m)
        eng.step = step
        return eng, ctx
    BN.EI.build = build

    def step_fill(GS, s, j, qc, kc, vc, gc, bc, o, L, d, SS, l2, m, Hh, Hk, DK, DV, MM, NW, NWC, PER):
        mode = d['mode']
        assert d170.DM == 0 and d170.kw(j, d) == {} and DK == DV == 128 and MM == 8 and m == mode.shape[0]
        if j not in C.CS: C.CS[j] = (torch.zeros(L.H, 3, device=SS.device), torch.zeros(m, L.H, 5, device=SS.device))      # step_near's counters of writes; the rows' records stack them
        write(j, L, d, (qc, kc, vc, gc, bc), o, mode, PER, l2, Hk)
        L32, d32 = BN.ls126.lay32(L, d, m)
        GS.step(qc, kc, vc, gc, bc, o, L32, d32, SS, L32.xcls, l2, m, Hh, Hk, DK, DV, MM, NW=NW, nw=NWC, per=None, mode=mode, msel=0, qsh=0)
        C.CS[j][1][..., 0].add_((mode >= 2).float()[:, None])
        if j == ST['NL'] - 1: ST['tt'].add_((mode >= 1).int())
    print('[s300r] state write: FILL (once in 9) with the drivers\' own codec, nearest; fp32 phase as before', flush=True)
    return step_fill


def finish(out):
    F = sum(int(f['fc'].sum()) for f in ST['F']); n = ST.get('new', 0); held = 24 * sum(ST['F'][0][q].numel() * ST['F'][0][q].element_size() for q in ('fk', 'fv', 'fvs', 'fg', 'fb')) // ST['m']
    np.savez(out + '.s300.npz', folds=F, rows=n, ring_bytes=held, rids=[str(x) for x in ST.get('rid', [])])
    print(f'[s300r] folds of single heads {F}, rows started {n}, ring {held:,} B a row (+ {CNT:,} B charged for counts)', flush=True)
