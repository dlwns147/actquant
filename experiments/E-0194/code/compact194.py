"""compact194.py: drop ended rows from the forward pass of the br185-based drivers (br190.py, lin191.py, lin194.py, cmp191.py); none of them is edited or copied, the script runs unchanged under runpy.
usage: compact194.py DRIVER.py --spec S --out O     same env as the driver (E191_LIN, E191_CMP, E168_PLAN, E93_MF ...). Also written: O.compact.json
How. Engine storage keeps its MF rows; engine98i.step(sl, toks, m) already runs the forward on VIEWS of rows [0, m) with one CUDA graph per m (its row tiers, never used by br185: it always passes MF). When the
live rows fit a smaller size (E194_FRAC of MF, default 0.9 .. 0.1, or E194_SIZES in rows; rounded up to 4 rows), live rows at slots >= m are copied (engine98f._move: KV arenas and rings, conv state, codes, aux,
queue, fp32 slab, mode, lengths, stage metadata) into free slots < m, with what lives outside the engine: d170.TT (encode count = phase of the 2-bit dither) and SB, br190's S (statistics, active rows), the law's
P / V of lin191 / lin194; the scratch and statistics of cmp191 are cut to m rows (sums over rows, restored at the end). The next step runs eagerly and records a new graph; the old graph is freed first.
The driver still sees MF rows in the spec's order (class Logical): items, sampler generators, hist, output order are untouched; logits come back at the row's own index, 0 for ended rows.
Randomness: RSR has none (greedy choice by the read table). The 2-bit dither is a function of (the row's encode count TT, layer, head, element), not of the slot; TT moves with the row. The sampler draws from the
item's own generator. So nothing depends on the slot; only batch-size effects of the matrix products (cuBLAS) remain, as for any change of MF.
Refused (the run goes on without compaction, reason printed): hook rows (arm / probe / record), klref rows, actions that read another row, an unknown state step."""
import os, sys, json, time, runpy
import torch
CFG = dict(sizes=None, frm=0, move_at=(), rec=None)     # test194c.py: explicit sizes, first step allowed, steps at which rows only change slot, recorder(step, live rows, logits)
KNOWN = ('step_ls_q', 'step_ls_rsr', 'step_lin', 'step_cmp'); LOG = {}


class Items(list):
    def __init__(s, L, n): super().__init__([None] * n); s.L = L
    def __setitem__(s, r, it): super().__setitem__(r, it); s.L.sl.items[s.L.p[r]] = it
class Fwd:
    """lens[r] = x, done.pop(r, None) in the driver's row index"""
    def __init__(s, L, n): s.L, s.n = L, n
    def __getitem__(s, r): return getattr(s.L.sl, s.n)[s.L.p[r]]
    def __setitem__(s, r, x): getattr(s.L.sl, s.n)[s.L.p[r]] = x
    def pop(s, r, *a): return getattr(s.L.sl, s.n).pop(s.L.p[r], *a)
class Logical:
    """the slice as the driver sees it: row r of the spec, stored at slot p[r]"""
    def __init__(s, sl, MF): s.sl, s.MF, s.m = sl, MF, MF; s.p = list(range(MF)); s.items = Items(s, MF); s.lens, s.done = Fwd(s, 'lens'), Fwd(s, 'done')
    state = property(lambda s: s.sl.state)              # used by the driver only before the first move (admission); later actions go through apply() below
    def join(s, r, *a): return s.sl.join(s.p[r], *a)
    def set_meta(s, r): return s.sl.set_meta(s.p[r])


def refused(rows, step_ls):
    ids = {x['rid'] for x in rows}; acts = [a for x in rows for ac in [t[1] for t in x.get('sched', [])] + [x.get('actions') or []] for a in ac]
    if any(x.get('arm') or x.get('probe') or x.get('record') is not None for x in rows): return 'hook rows'
    if any(x.get('klref') for x in rows): return 'klref rows (the reference row must stay)'
    if any(a.split('@')[0].split(':')[1:2] and a.split('@')[0].split(':')[1] in ids for a in acts): return 'an action reads another row'
    if step_ls.__name__ not in KNOWN: return f'unknown state step {step_ls.__name__}: its per-row tensors are not known here'
    return None


class Compactor:
    def __init__(s, eng, BR, rows):
        import ls126, d170
        s.eng, s.BR, s.d170 = eng, BR, d170; s.MF = BR.EF.MF; s.inner = eng.step; s.full = {}; s.n = 0; s.ev = []; s.seg = None; s.last = 0; s.L = None
        s.g = ls126.step_ls.__globals__; s.ST = s.g.get('ST') if ls126.step_ls.__name__ == 'step_lin' and 'ST' in s.g else (s.g['L1'].ST if ls126.step_ls.__name__ == 'step_lin' else None)
        s.CS, s.BUF = (s.g['CS'], s.g['BUF']) if ls126.step_ls.__name__ == 'step_cmp' else (None, None)
        a = BR.apply185; s.R = a.__globals__ if a.__name__ == 'apply190' else None
        if s.R: s.fin = {}; s.R['retire'] = s.retire       # br190 keys its statistics by slot; the final ones must carry the driver's row
        s.why = refused(rows, ls126.step_ls); f = lambda x: min(s.MF, -(-int(round(x)) // 4) * 4)
        z = CFG['sizes'] or [int(x) for x in os.environ.get('E194_SIZES', '').split(',') if x]; fr = [float(x) for x in os.environ.get('E194_FRAC', '0.9,0.8,0.7,0.6,0.5,0.4,0.3,0.2,0.1').split(',')]
        s.sizes = sorted(set(z or [f(x * s.MF) for x in fr])); s.apply0 = a; BR.apply185 = s.apply
        print(f'[compact194] {ls126.step_ls.__name__}: ' + (f'OFF, {s.why}' if s.why else f'row sizes {s.sizes} below {s.MF}'), flush=True)
    def slice(s, eng, Tmax): s.L = Logical(type(eng).slice_cls(eng, Tmax), s.MF); return s.L
    def apply(s, eng, L, todo, rid2row, hook): return s.apply0(eng, L.sl, [(L.p[r], a) for r, a in todo], {k: L.p[r] for k, r in rid2row.items() if L.p[r] is not None}, hook)
    def retire(s, r, stA):
        """br190.retire, with the row's final statistics kept under the driver's row"""
        S = s.R['S']; l = s.L.p.index(r); s.fin[l] = (S.st[:, r].clone().cpu().numpy(), S.writes[r], S.kind[r]); S.active.pop(r)
        for d in stA.values(): d['mode'][r] = 1
        if not S.active: S.done, S.writes, S.kind = ({k: v[i] for k, v in s.fin.items()} for i in range(3))
    def move(s, r, r2):
        L, sl = s.L, s.L.sl; assert sl.items[r] is not None and sl.items[r2] is None; l = L.p.index(r)
        if r2 in L.p: L.p[L.p.index(r2)] = None            # the ended row that was stored there
        s.eng._move(sl, r, sl, r2); L.p[l] = r2; T = s.d170.TT, s.d170.SB
        for t in T[:1] if T[0] is T[1] else T:
            if t is not None: t[..., r2] = t[..., r].clone()
        if s.ST:
            for q in s.ST.values():
                for n in 'PV': x = q[n].view(L.m, -1, *q[n].shape[1:]) if q[n].numel() else None; x is not None and x[r2].copy_(x[r])
        if s.R and r in s.R['S'].active:
            S = s.R['S']; S.st[:, r2] = S.st[:, r]; S.st[:, r] = 0
            for d in (S.active, S.writes, S.kind): d[r2] = d.pop(r)
            for d in sl.state['S'].values(): d['mode'][r] = 1      # the slot left behind must not go on as an RSR row (statistics)
    def cut(s, m):
        m0 = s.L.m
        if s.ST:
            for q in s.ST.values():
                for n in 'PVabc': q[n] = q[n][:q[n].shape[0] // m0 * m]
        if s.CS is not None:
            for n, t in s.BUF.items(): s.full.setdefault(('B', n), t); s.BUF[n] = t[:m]
            for j, (c, t) in s.CS.items(): s.full.setdefault(('C', j), t); s.CS[j] = (c, t[:m])
        s.L.m = m
    def before(s, live):
        """slot changes before this step"""
        L, sl = s.L, s.L.sl; n = len(live); m = min([z for z in s.sizes if z >= n and z < L.m] or [L.m]) if s.n >= CFG['frm'] else L.m; only = s.n in CFG['move_at']
        if m == L.m and not only: return
        t = time.time(); torch.cuda.synchronize()
        if s.R:
            S = s.R['S']
            for r in [r for r in S.active if sl.items[r] is None]: s.retire(r, S.active[r])
        slots = [L.p[r] for r in live]; hi = sorted(slots) if only else [r for r in slots if r >= m]; free = [r for r in range(m) if sl.items[r] is None]
        for r, r2 in zip(hi, free): s.move(r, r2)
        m0 = L.m
        if m < m0:
            s.cut(m)
            for v in sl.views.values(): v.graph = None; v._gout = None      # views stay (ls126._C is keyed by id of their dicts); the memory of the old graph goes back before the new one
            s.eng._pool = None; torch.cuda.empty_cache()
        torch.cuda.synchronize(); s.close(t); s.ev.append(dict(step=s.n, live=n, m0=m0, m=m, moved=min(len(hi), len(free)), move_s=time.time() - t)); s.seg = None; s.last = s.n; s.t0 = t
    def close(s, t):
        """speed of the segment that ends now; its first two steps (eager + capture) are not in it"""
        if s.seg and s.n - s.seg[0] > 0: r = dict(rows=s.L.m, steps=s.n - s.seg[0], per_s=(s.n - s.seg[0]) / (t - s.seg[1])); s.ev.append(r); print(f"[compact194] {r['steps']} steps on {r['rows']} rows: {r['per_s']:.2f} steps/s", flush=True)
    def step(s, L, toks, m=None):
        if s.why: lg = s.inner(L.sl, toks, m); live = [r for r in range(s.MF) if L.items[r] is not None]
        else:
            live = [r for r in range(s.MF) if L.items[r] is not None]; s.before(live); now = time.time()
            if s.seg is None and s.n >= s.last + 2: s.seg = (s.n, now)
            if s.n == s.last + 2 and s.ev: print(f"[compact194] step {s.last}: live {len(live)}, rows {s.ev[-1]['m0']} -> {L.m}, moved {s.ev[-1]['moved']}, move + eager step + capture {now - s.t0:.1f} s", flush=True)
            if all(L.p[r] == r for r in live) and L.m == s.MF: lg = s.inner(L.sl, toks, m)
            else:
                sl_ = [L.p[r] for r in live]; assert max(sl_) < L.m; t = torch.full((L.m,), s.eng.pad_id, dtype=toks.dtype); t[sl_] = toks[live]; x = s.inner(L.sl, t, L.m); x = x.reshape(L.m, -1)
                lg = x.new_zeros(s.MF, x.shape[1]); lg[torch.tensor(live, device=x.device)] = x[torch.tensor(sl_, device=x.device)]
        if CFG['rec']: CFG['rec'](s.n, live, lg)
        s.n += 1; return lg
    def end(s, out):
        if s.R:
            for r in list(s.R['S'].active): s.retire(r, s.R['S'].active[r])
        for (k, n), t in s.full.items():
            if k == 'B': s.BUF[n] = t
            else: s.CS[n] = (s.CS[n][0], t)
        if not s.why: s.close(time.time()); json.dump(dict(sizes=s.sizes, events=s.ev, steps=s.n), open(out + '.compact.json', 'w'))
        LOG[out] = s.ev


def run(script, argv):
    """the driver as a script, with br185.main's engine wrapped (outermost: after every wrapper the driver installs)"""
    sys.argv = [script] + argv; sys.path.insert(0, os.path.dirname(os.path.abspath(script))); import br185 as BR
    main0 = BR.main; arg = lambda n: argv[argv.index(n) + 1]
    def main():
        b1 = BR.EI.build; C = []
        def build(*a, **k):
            eng, ctx = b1(*a, **k); c = Compactor(eng, BR, json.load(open(arg('--spec')))['rows']); C.append(c); eng.step, eng.slice_cls = c.step, c.slice; return eng, ctx
        BR.EI.build = build
        try: main0(); C[0].end(arg('--out'))
        finally: BR.EI.build = b1
    BR.main = main
    try: return runpy.run_path(script, run_name='__main__')
    finally: BR.main = main0; sys.path.pop(0)


if __name__ == '__main__': run(sys.argv[1], sys.argv[2:])
