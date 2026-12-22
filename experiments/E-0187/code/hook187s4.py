"""E-0187 step 4 hook: hook187.Hook187 (stage-1 forced-scoring hook, frozen file untouched) + a row-batched Q9 arm 'QB' for long forced runs.

QB = hook187 'Q' arm semantics with the engine's decode-start convention (= par187.Hook2 init='stored', the r11-validated gen187 convention):
  the row is in mode 0 (ls126 f32 slab, exact GDN step) from decode write t0 (driver action stopq@all at t_b = t0 = 1: f32 = the stored prompt-end
  state decoded at its own phase TT - 1, PW queue empty); no boundary re-encode; commit phases cc = TT0, TT0 + 1, ... (one per commit).
  After the kernel's write (the read of this step used the exact state, as in the engine):
    non-commit:  f32 += beta k (fp8(v) - v)^T                  (the stored 264 B slot holds fp8 v with fp16 scale; k, g, beta are exact in it)
    commit:      f32 := dec(Q(f32)) via hook187's reenc (statecodecs.fit_codes as patched by d170, the engine codec) + hook185.dec_O at phase cc
  Commit schedule: commit at write n iff (n - anchor + 1) % p == 0 (anchor = t0: writes 9, 18, ... for p = 9), or n == fc (forced commit); after a
  forced commit the period restarts (anchor := fc + 1, set by post_step()).
  Phase (recorded by the driver BEFORE the step): ph(n) = (n - anchor) % p = number of exact pending writes, before the current one, on top of the
  checkpoint the read of write n sees (0 = first read after a commit; natural Q9: ph = (n - 1) % 9).
  Interventions (cfg restore + exr = the EX row's slot): after the above, on every GDN layer, the heads of the chosen width set take the EX row's
  state of this step: restore '2' = 2-bit heads, 'hi' = heads wider than 2 bits, 'all' = every head (smoke gate: the row must equal EX).
The per-row arithmetic is hook187's (same functions: fp8_rows / fp8_val / reenc / dec_O, same elementwise expression order); rows are batched.
'Q' rows (stage-1 per-row path) with cfg init='stored' are also accepted (smoke parity row Q9s vs QB)."""
import torch
import hook187 as HK7
import hook185 as H5

K = V = 128


class Hook4(HK7.Hook187):
    def __init__(s, *a, **k):
        super().__init__(*a, **k)
        s.anchor = {}; s.cc = {}; s._hm = {}

    def add_arm(s, slot, cfg):
        cfg = dict(cfg)
        assert cfg.get('ex') is None, 'step 4: no per-head stats rows (use exr for the restore source)'
        super().add_arm(slot, cfg)
        if cfg['kind'] == 'QB': s.anchor[slot] = int(cfg['t0'])

    # ---------------------------------------------------------------- schedule
    def commit_qb(s, r):
        c = s.arms[r]; n = s.n[r]
        if c.get('fc') is not None and n == int(c['fc']): return True
        return (n - s.anchor[r] + 1) % c['p'] == 0

    def phase(s, r):
        """writes since the checkpoint the read of the coming write sees (call before the step)"""
        c = s.arms[r]
        if c['kind'] == 'QB': return (s.n[r] - s.anchor[r]) % c['p']
        if c['kind'] == 'Q': return (s.n[r] - c['t0']) % c['p']
        return -1

    def post_step(s):
        for r, c in s.arms.items():
            if c['kind'] == 'QB' and r in s.live and c.get('fc') is not None and s.n[r] == int(c['fc']): s.anchor[r] = int(c['fc']) + 1

    def head_mask(s, j, which, dev):
        key = (j, which)
        if key not in s._hm:
            b = torch.tensor(list(s._L[j].bits), device=dev)
            s._hm[key] = {'2': b == 2, 'hi': b != 2, 'all': torch.ones_like(b, dtype=torch.bool)}[which]
        return s._hm[key]

    # ---------------------------------------------------------------- per GDN layer
    def layer(s, j, qc, kc, vc, gc, bc, o, d, SS, l2, m, run_kernel, te_all):
        for r, c in s.arms.items():          # stage-1 'Q' rows with the engine convention (= par187.Hook2)
            if c['kind'] == 'Q' and c.get('init') == 'stored' and r in s.live and s.win(r) and (r, j) not in s.st:
                s.st[(r, j)] = dict(cc=int(te_all[r]))
        qb = [r for r, c in s.arms.items() if c['kind'] == 'QB' and r in s.live and s.win(r)]
        if not qb: return super().layer(j, qc, kc, vc, gc, bc, o, d, SS, l2, m, run_kernel, te_all)

        def run2():
            run_kernel()
            s.qb_post(j, qb, kc, vc, bc, d, l2, m, te_all)
        return super().layer(j, qc, kc, vc, gc, bc, o, d, SS, l2, m, run2, te_all)

    def qb_post(s, j, qb, kc, vc, bc, d, l2, m, te_all):
        Hh, Hk, REP, dev = s.H, s.Hk, s.REP, s.dev; L = s._L[j]; f = d['f32']
        for r in qb:
            assert int(d['mode'][r]) == 0, ('E-0187 s4: QB row must be in mode 0 (stopq at t_b)', r, j)
            if r not in s.cc: s.cc[r] = {}
            if j not in s.cc[r]: s.cc[r][j] = int(te_all[r])          # first decode write: checkpoint = stored prompt-end codes, first commit phase TT0
        com = [r for r in qb if s.commit_qb(r)]; non = [r for r in qb if r not in com]
        if non:
            ia = torch.tensor(non, device=dev)
            k = kc.view(m, Hk, K).float()[ia]
            if l2: k = H5.l2n(k)
            kr = k.repeat_interleave(REP, 1); be = bc.view(m, Hh).float()[ia]; v = vc.view(m, Hh, V).float()[ia]
            c8, s8 = HK7.fp8_rows(v, torch.float16); dv = HK7.fp8_val(c8, s8) - v
            f[ia] = f[ia] + be[:, :, None, None] * kr[:, :, :, None] * dv[:, :, None, :]
        if com:
            ia = torch.tensor(com, device=dev); cc = torch.tensor([s.cc[r][j] for r in com], device=dev, dtype=te_all.dtype)
            pre = f[ia].clone(); s.reenc(j, L, d, ia, pre, cc)
            f[ia] = H5.dec_O(L, d, ia, cc, j)
            for r in com: s.cc[r][j] += 1
        for r in qb:
            c = s.arms[r]
            if c.get('restore'):
                hm = s.head_mask(j, c['restore'], dev); f[r][hm] = f[int(c['exr'])][hm]
