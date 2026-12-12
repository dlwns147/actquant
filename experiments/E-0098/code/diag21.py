"""E-0098 exec_21 second pass (bench21's helpers: the source of bench21.py up to its '# ---- eq' line is executed here).
  diag   : where cls / v4nw2 differ from v4 after one step at the dump's own 8 rows (per head: o values, code bytes, aux bytes).
  oracle : codec oracle per variant, 3 chained steps at 8 rows: the pre-encode block O' (X after pass 1) is re-encoded by
           statecodecs.fit_codes (E-0067, = step_quant.fit) and compared with the stored codes / factors decoded in torch:
           heads with any code difference, max |stored - oracle| in units of the oracle's code step (r_full * c).
  abl    : decomposition at R rows (v4-equivalent BC = 0 kernel and the class kernel, one part off at a time) + per class.
  uni4   : every head 4-bit, same layout rules, no pivots.
usage: python diag21.py <first.pt> <out.json> [R=512]"""
import sys, os, json
import torch
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'bench21.py')).read()
R0 = sys.argv[3] if len(sys.argv) > 3 else '512'
sys.argv = [sys.argv[0], sys.argv[1], sys.argv[2], R0]
exec(src[:src.index('# ---- eq')])
sys.path.insert(0, '/SSD/actquant_rloop/work/rloop/experiments/E-0067/code')
STAGES = os.environ.get('B21_STAGES', 'diag,oracle,abl,uni4').split(',')
VARS = {'v4': None, 'v4nw2': dict(v4=True, NW=2), 'cls': dict(cls=True), 'cls_nw2': dict(cls=True, NW=2), 'cls_nw2_4': dict(cls=True, NW=2, NW2=4), 'cls1': dict(cls=True, one=True), 'cls1_nw2': dict(cls=True, one=True, NW=2)}


def dump():
    json.dump(res, open(out, 'w'), indent=1, default=str)


def p12(E, d, kw, part):
    """run pass 1 (part 1) or pass 2 (part 2) of a variant."""
    if kw is None or kw.get('v4'):
        NW = 4 if kw is None else kw['NW']
        R, Hh, Hk, DK, DV, M = E['R'], E['Hh'], E['Hk'], E['DK'], E['DV'], E['M']; o = E['o']; qa = (d['qp'], d['qps'], d['qv'], d['qvs'])
        if part == 1:
            GK._p1[(R * Hh, E['nbk'])](E['qc'], E['kc'], E['vc'], E['gc'], E['bc'], o, E['meta'], d['codes'], d['aux'], E['NB'], E['NA'], *qa, E['X'], E['ps'], E['qn'], E['qns'], o, o, o, DK ** -0.5,
                                       H=Hh, HK=Hk, REP=Hh // Hk, K=DK, V=DV, M=M, L2=l2, CHECK=False, CB=32, num_warps=NW, enable_fp_fusion=False)
        else:
            GK._p2[(R * Hh, E['nbk'])](E['kc'], E['vc'], E['bc'], E['meta'], w, d['codes'], d['aux'], E['NB'], E['NA'], *qa, E['X'], E['ps'], E['qn'], E['qns'],
                                       H=Hh, HK=Hk, REP=Hh // Hk, K=DK, V=DV, M=M, L2=l2, CB=32, num_warps=NW, enable_fp_fusion=False)
    else:
        run_x(E, d, p1=(part == 1), p2=(part == 2), **kw)
    return E['o']


def head_regions(E):
    """per head: (code byte range, aux element range) from meta (next head's offset or the row size)."""
    mt = E['meta'].tolist(); H = len(mt); K, V = E['DK'], E['DV']; out_ = []
    for h, (b, co, ao, _) in enumerate(mt):
        nc = 0 if b == 16 else K * V * b // 8
        na = K * V if b == 16 else ((K * V // 32 + V) if b == 2 else (K + V))
        out_.append((b, co, co + nc, ao, ao + na))
    return out_


def decode_torch(E, d):
    """stored state -> (z [R,H,K,V] codes as levels, r_full, c) for non-pivot heads (torch, from the layout)."""
    R, H, K, V = E['R'], E['Hh'], E['DK'], E['DV']
    Z = torch.zeros(R, H, K, V, device='cuda'); RF = torch.zeros_like(Z); Cc = torch.zeros(R, H, 1, V, device='cuda')
    for h, (b, c0, c1, a0, a1) in enumerate(head_regions(E)):
        if b == 16: continue
        by = d['codes'][:, c0:c1].to(torch.int32)                               # [R, K*V*b/8]
        bits = ((by[:, :, None] >> torch.arange(8, device='cuda', dtype=torch.int32)) & 1).reshape(R, -1)[:, :K * V * b].view(R, K * V, b)
        code = (bits * (1 << torch.arange(b, device='cuda', dtype=torch.int32))).sum(-1).view(R, K, V).float()
        ax = d['aux'][:, a0:a1].float()
        if b == 2:
            Z[:, h] = code * 2 - 3; RF[:, h] = ax[:, :K * V // 32].view(R, K, V // 32).repeat_interleave(32, -1); Cc[:, h, 0] = ax[:, K * V // 32:]
        else:
            Z[:, h] = code - (2 ** (b - 1) - 1); RF[:, h] = ax[:, :K, None].expand(R, K, V); Cc[:, h, 0] = ax[:, K:]
    return Z, RF, Cc


if 'diag' in STAGES:
    E, st0 = setup(8); regs = head_regions(E); D_ = {}
    dr = {n: t.clone() for n, t in st0.items()}; o_r = run_v4(E, dr).clone().view(8, E['Hh'], -1)
    for name in [n for n in os.environ.get('B21_DIAG', 'cls,v4nw2,cls_nw2').split(',')]:
        dv = {n: t.clone() for n, t in st0.items()}; o_v = go(E, dv, VARS[name]).clone().view(8, E['Hh'], -1)
        per = {}
        for h, (b, c0, c1, a0, a1) in enumerate(regs):
            no = int((o_v[:, h].view(torch.int16) != o_r[:, h].view(torch.int16)).sum())
            nc = int((dv['codes'][:, c0:c1] != dr['codes'][:, c0:c1]).sum()); na = int((dv['aux'][:, a0:a1].view(torch.int16) != dr['aux'][:, a0:a1].view(torch.int16)).sum())
            if no or nc or na: per[h] = dict(bits=b, o=no, code_bytes=nc, aux=na)
        D_[name] = per; print('diag', name, per, flush=True)
    res['diag'] = D_; dump()

if 'oracle' in STAGES:
    import statecodecs as SC
    E, st0 = setup(8); bits = E['meta'][:, 0].clone(); piv = (bits == 16)
    O_ = {}
    for name, kw in [(n, VARS[n]) for n in os.environ.get('B21_OR', ','.join(VARS)).split(',')]:
        d = {n: t.clone() for n, t in st0.items()}; rr = []
        for step in range(3):
            p12(E, d, kw, 1); x = E['X'].view(8, E['Hh'], E['DK'], E['DV']).clone(); p12(E, d, kw, 2)
            ref, zr, rfull, c, integer = SC.fit_codes(x, bits, w, 32, None)
            Z, RF, Cc = decode_torch(E, d)
            got = (RF * Cc) * Z
            stp = (rfull * c).abs().clamp_min(1e-30)
            dz = ((got - ref).abs() / stp)[:, ~piv]
            hz = dz.flatten(2).amax(-1)
            zd = (Z != zr)[:, ~piv]
            rr.append(dict(step=step + 1, heads=int((~piv).sum()) * 8, heads_code_diff=int(zd.flatten(2).any(-1).sum()), codes_diff=int(zd.sum()), codes=int(zd.numel()),
                           heads_le1step=int(((hz > 0) & (hz <= 1.001)).sum()), heads_gt1step=int((hz > 1.001).sum()), code_step_max=round(float(hz.max()), 4),
                           r_diff=int((RF != rfull)[:, ~piv].sum()), c_diff=int((Cc != c.expand_as(Cc))[:, ~piv].sum())))
        O_[name] = rr; print('oracle', name, rr, flush=True)
    res['oracle'] = O_; dump()

if 'abl' in STAGES:
    R = int(R0); E, st0 = setup(R); d = {n: t.clone() for n, t in st0.items()}; A = {}
    for tag, base in (('x0', dict()), ('cls', dict(cls=True)), ('cls_nw2', dict(cls=True, NW=2))):
        A[tag + ':full'] = timeit(lambda: run_x(E, d, **base))
        A[tag + ':p1'] = timeit(lambda: run_x(E, d, p2=False, **base))
        A[tag + ':p2'] = timeit(lambda: run_x(E, d, p1=False, **base))
        for sw in ('DEC', 'QAP', 'QLOOP', 'PWT', 'WX'):
            A[f'{tag}:p1-no{sw}'] = timeit(lambda: run_x(E, d, p2=False, **base, **{sw: 0}))
        A[f'{tag}:p1-bare'] = timeit(lambda: run_x(E, d, p2=False, **base, DEC=0, QAP=0, QLOOP=0, PWT=0, WX=0))
        for sw in ('ENC', 'QSH'):
            A[f'{tag}:p2-no{sw}'] = timeit(lambda: run_x(E, d, p1=False, **base, **{sw: 0}))
        A[f'{tag}:p2-bare'] = timeit(lambda: run_x(E, d, p1=False, **base, ENC=0, QSH=0))
        print('abl', tag, {k: v for k, v in A.items() if k.startswith(tag + ':')}, flush=True)
    A['v4_p1'] = timeit(lambda: p12(E, d, None, 1)); A['v4_p2'] = timeit(lambda: p12(E, d, None, 2))
    res['abl'] = A
    C = {}
    for c, hl in E['cls'].items():
        C[c] = dict(heads=hl.numel(), p1=timeit(lambda: run_x(E, d, cls=True, only=c, p2=False)), p2=timeit(lambda: run_x(E, d, cls=True, only=c, p1=False)))
        C[c]['ms_per_head'] = round((C[c]['p1'] + C[c]['p2']) / hl.numel(), 4)
    res['cls'] = C; print('cls', C, flush=True); dump()
    del E, st0, d; torch.cuda.empty_cache()

if 'ms' in STAGES:
    M_ = {}
    for R in [int(x) for x in os.environ.get('B21_ROWS', '128,416,512').split(',')]:
        E, st0 = setup(R); d = {n: t.clone() for n, t in st0.items()}
        M_[R] = {'v4': timeit(lambda: run_v4(E, d))}
        for n in os.environ.get('B21_MS', 'cls,cls1,cls1_nw2').split(','): M_[R][n] = timeit(lambda: go(E, d, VARS[n]))
        print('ms', R, M_[R], flush=True); del E, st0, d; torch.cuda.empty_cache()
    res['ms2'] = M_; dump()

if 'eq' in STAGES:
    E, st0 = setup(512); ref = {n: t.clone() for n, t in st0.items()}; oref = [run_v4(E, ref).clone() for _ in range(3)]; Q = {}
    for name in os.environ.get('B21_EQ', 'cls,cls1').split(','):
        dd = {n: t.clone() for n, t in st0.items()}; dif = {}
        for s_ in range(3):
            o = go(E, dd, VARS[name]).clone(); dif[f'o{s_ + 1}'] = int((o.view(torch.int16) != oref[s_].view(torch.int16)).sum())
        dif.update(cmp(dd, ref)); Q[name] = dif; print('eq', name, dif, flush=True)
    res['eq2'] = Q; dump(); del E, st0, ref, dd; torch.cuda.empty_cache()

if 'uni4' in STAGES:
    R = int(R0); Hh = D['v'].shape[2]; K = D['k'].shape[3]
    m4 = torch.tensor([[4, h * K * K // 2, h * 2 * K, -1] for h in range(Hh)], dtype=torch.int32, device='cuda')
    E, st0 = setup(R, meta=m4, NB=Hh * K * K // 2, NA=Hh * 2 * K, uni=True); d = {n: t.clone() for n, t in st0.items()}
    bits0 = [4] * Hh
    res['uni4'] = dict(v4=timeit(lambda: run_v4(E, d)), v4nw2=timeit(lambda: run_v4(E, d, 2)), cls=timeit(lambda: run_x(E, d, cls=True)),
                       cls_nw2=timeit(lambda: run_x(E, d, cls=True, NW=2)), bytes_per_row=sum(t.numel() * t.element_size() for t in d.values()) // R)
    print('uni4', res['uni4'], flush=True); dump()
print('DONE', flush=True)
