"""E-0126 p10 step 1: K3-LS20 in the packed engine (row 'K3S20' with E126_LS=<L*>; E126_LS unset / 0 = off = the S20 arm unchanged).
Semantics = E-0132 fq125 (late switch): a row's recurrent state is the exact fp32 state while the row has processed fewer than L* tokens
(prompt + decode steps = sl.lens[r]); when it has processed L* tokens the state is encoded ONCE to the S plan (statecodecs.fit_codes of the exact
state = what FastStore.join does at prompt end), the PW queue is emptied, and the row runs the S-plan step (GGA + PW) from then on.
Storage per row and GDN layer: the S-plan store of engine98y (codes / aux / queue) + d['f32'] fp32 [MF, H, K, V] + d['mode'] int32 [MF] (one tensor shared
by all layers; 0 = fp32 phase, 1 = S plan). _move (compaction) copies every key of d, so f32 / mode move with the row. bytes_per_seq (memory tier) counts f32.
Per step (inside the CUDA graph) two _sts launches per layer: the S-plan classes with MSEL=1 and the all-fp32 layout (gdn126.Lay([32]*H), BC 32 branch of _sts =
the fp32 arm's arithmetic, state in the f32 slab) with MSEL=0; a program whose row has the other mode loops 0 times.
Switch (eager, between steps, in EngineI.step wrapper): rows with lens == L* after the step -> reencode(): per layer fit_codes on the f32 rows, packed like vjoin.
join: the original join writes the S codes of the prompt-end state (kept), the f32 slab gets the prompt-end O, mode = 0 if prompt length < L* else 1."""
import os
import torch
LS = int(os.environ.get('E126_LS', '0'))
LSB = os.environ.get('E126_LSB', '1') == '1'      # 1 = one fit_codes call for all rows switching in a step; 0 = one call per row (bitwise = join's batch-1 codec)
CHK = os.environ.get('E126_LSCHK', '0') == '1'
STATS = dict(switches=0, reencode_s=0.0, calls=0, chk_bytes=0, chk_differ=0, join_bytes=0, join_differ=0)
_C = {}


def lay32(L, d, MF):
    k = id(d)
    if k not in _C:
        import gdn126 as G
        L32 = G.Lay([32] * L.H, L.w.cpu(), L.w.device)
        d32 = dict(codes=d['codes'], aux=d['f32'].view(MF, -1).view(torch.float16), qp=d['qp'], qps=d['qps'], qv=d['qv'], qvs=d['qvs'])
        _C[k] = (L32, d32)
    return _C[k]


def step_ls(GS, s, j, qc, kc, vc, gc, bc, o, L, d, SS, l2, m, Hh, Hk, DK, DV, MM, NW, NWC, PER):
    mode = d['mode']
    GS.step(qc, kc, vc, gc, bc, o, L, d, SS, L.xcls, l2, m, Hh, Hk, DK, DV, MM, NW=NW, nw=NWC, per=PER, mode=mode, msel=1)
    L32, d32 = lay32(L, d, mode.shape[0])
    GS.step(qc, kc, vc, gc, bc, o, L32, d32, SS, L32.xcls, l2, m, Hh, Hk, DK, DV, MM, NW=NW, nw=NWC, per=None, mode=mode, msel=0, qsh=0)
    # qsh=0: the fp32 launch must not touch the (shared) PW queue of S-plan rows; the S-plan launch's queue shift on fp32-phase rows is junk, zeroed at the switch


def _plan(s, j):
    return s.base._pd.get((j, s.dev)) or (s.base.plan[j][0].to(s.dev), s.base.plan[j][1].to(s.dev))


def _write(ss, st, groups):
    import statecodecs as C, packed98 as P, pre126 as PR
    for j in st['S']:
        d = st['S'][j]; L = ss.lay[j]; bits, w = _plan(ss, j)
        for g in groups:
            x = d['f32'][g]; R = g.numel()
            _, z, r_full, c, _i = C.fit_codes(x, bits, w, ss.base.group, None)
            for b, (hs, cidx, aidx) in PR._plan(L, x.device).items():
                n = hs.numel()
                if b == 32: val = x[:, hs].float().contiguous().view(torch.float16).reshape(R, n, -1); d['aux'][g[:, None, None], aidx[None]] = val; continue
                if b == 16: d['aux'][g[:, None, None], aidx[None]] = x[:, hs].half().reshape(R, n, -1); continue
                zz = z[:, hs]; off = (zz + 3) / 2 if b == 2 else zz + (2 ** (b - 1) - 1)
                d['codes'][g[:, None, None], cidx[None]] = P.pack_codes(off.reshape(R * n, *off.shape[2:]), b).reshape(R, n, -1)
                rr = r_full[:, hs][..., ::32] if b == 2 else r_full[:, hs][..., :1]
                d['aux'][g[:, None, None], aidx[None]] = torch.cat([rr.half().reshape(R, n, -1), c[:, hs].half().reshape(R, n, -1)], 2)


@torch.no_grad()
def reencode(s, sl, rows):
    """exact fp32 state of rows -> S-plan codes / aux (same codec call + packing as join / vjoin), queue emptied, mode 1.
    E126_LSCHK=1: also redo it one row at a time (= join's batch-1 codec call) and count the bytes that differ (STATS chk_*)."""
    st = sl.state; ia = torch.tensor(rows, dtype=torch.long, device=s.state_store.dev)
    _write(s.state_store, st, [ia] if LSB else [ia[i:i + 1] for i in range(len(rows))])
    if CHK:
        for j, d in st['S'].items():
            a0, c0 = d['aux'][ia].clone(), d['codes'][ia].clone()
            _write(s.state_store, {'S': {j: d}}, [ia[i:i + 1] for i in range(len(rows))])
            STATS['chk_bytes'] += a0.numel() * 2 + c0.numel(); STATS['chk_differ'] += int((a0.view(torch.uint8) != d['aux'][ia].view(torch.uint8)).sum()) + int((c0 != d['codes'][ia]).sum())
    for j, d in st['S'].items():
        for nme in ('qp', 'qps', 'qv', 'qvs'): d[nme][ia] = 0
    next(iter(st['S'].values()))['mode'][ia] = 1


def install():
    import time
    import state98f as SF, packed98 as P, engine98i as EI
    _new = SF.FastStore.new_slice

    def new_slice(s):
        sl = _new(s)
        if s.fast_kind == 'S2_GGA_PW' and 'f32' not in next(iter(sl['S'].values())):
            mode = torch.zeros(P.MF, dtype=torch.int32, device=s.dev)
            for j, d in sl['S'].items(): d['f32'] = torch.zeros(P.MF, s.lay[j].H, SF.KD, SF.VD, dtype=torch.float32, device=s.dev); d['mode'] = mode
        return sl
    SF.FastStore.new_slice = new_slice
    _aj = P.ArenaSlice.join

    def aj(s, r, c1, L):
        s._ls_L = L; return _aj(s, r, c1, L)
    P.ArenaSlice.join = aj
    _join = SF.FastStore.join

    def join(s, sl, r, c1):
        _join(s, sl, r, c1)                    # S-plan codes of the prompt-end state
        if s.fast_kind != 'S2_GGA_PW': return
        # the EXACT prompt-end state = the S the prefill hands to the codec (captured by build()'s quantize wrapper); c1's / prefill_pw's state of a
        # quantized head is the codec reconstruction. Batched prefill: row index set by pre126.point_state (wrapped below)
        for j in range(len(s.eng_rec)):
            S = s._ex[s.li_of[j]]; b = s._exb if S.shape[0] > 1 else 0
            sl.state['S'][j]['f32'][r] = S[b].float()
        next(iter(sl.state['S'].values()))['mode'][r] = 0 if getattr(sl, '_ls_L', 0) < LS else 1
        if CHK:       # oracle: re-encoding the exact state (f32 slab) into row r must give the bytes the S-plan join just wrote
            ia = torch.tensor([r], dtype=torch.long, device=s.dev)
            for j, d in sl.state['S'].items():
                a0, c0 = d['aux'][ia].clone(), d['codes'][ia].clone(); _write(s, {'S': {j: d}}, [ia])
                STATS['join_bytes'] += a0.numel() * 2 + c0.numel()
                STATS['join_differ'] += int((a0.view(torch.uint8) != d['aux'][ia].view(torch.uint8)).sum()) + int((c0 != d['codes'][ia]).sum())
    SF.FastStore.join = join
    import pre126 as PR
    _ps = PR.point_state

    def point_state(s, bf, n):
        if s.state_store is not None: s.state_store._exb = bf or 0
        return _ps(s, bf, n)
    PR.point_state = point_state
    _build = EI.build

    def build(*a, **kw):
        eng, ctx = _build(*a, **kw); st = eng.state_store
        if getattr(st, 'fast_kind', None) == 'S2_GGA_PW':
            st._ex = {}; st._exb = 0; q0 = st.base.quantize

            def q(S, layer):
                if st.cur is None: st._ex[layer] = S.detach()
                return q0(S, layer)
            st.base.quantize = q
        return eng, ctx
    EI.build = build
    _bps = SF.FastStore.bytes_per_seq

    def bytes_per_seq(s):                      # the sizing call builds a throw-away MF-row slice (incl. the 48 MiB / row f32 slab) that stays in s.slices: free it
        had = bool(s.slices); r = _bps(s)
        if not had and s.slices: s.slices.pop(); torch.cuda.empty_cache()
        return r
    SF.FastStore.bytes_per_seq = bytes_per_seq
    _step = EI.EngineI.step

    def step(s, sl, toks, m=None):
        lg = _step(s, sl, toks, m)
        rows = [r for r in range(len(sl.items)) if sl.items[r] is not None and sl.lens[r] == LS]
        if rows:
            t = time.time(); reencode(s, sl, rows); torch.cuda.synchronize(); STATS['switches'] += len(rows); STATS['calls'] += 1; STATS['reencode_s'] += time.time() - t
        return lg
    EI.EngineI.step = step
    import atexit; atexit.register(lambda: print('[ls126] LS', LS, 'STATS', STATS, flush=True))
