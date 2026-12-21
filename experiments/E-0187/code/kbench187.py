"""E-0187 latency gate + kernel parity (pattern: E-0180 kbench170). State kernel of one decode step, ALL 24 layers of HX1017, N rows (256 as
the E-0169/E-0170 throughput runs), quad dither (DM 1), auto_max switches, synthetic inputs/states, CUDA events, median of R repeats.
Arms: deployed gdn126s.step; gdn187k.step7 with npend 0 / enc 1 (must be bitwise = deployed: kernel-level G1); D p=4 cycle (npend 0,1,2 append;
npend 3 commit) -> mean over the cycle; Q p=9 cycle (no PW queue: M = 1 zero queue, qsh 0; npend 0..7 append, 8 commit); no-queue baseline.
Parity (1 layer, 4 rows): deferred kernel over a p=4 cycle vs a torch replay of the deployed recurrence that skips only the intermediate
matrix quantisations (o per step, O' at the commit from the CHK scratch).
usage (container, GPU alone): kbench187.py out.json [N=256] [R=20]"""
import os, sys, json, torch
out = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 256; R = int(sys.argv[3]) if len(sys.argv) > 3 else 20
os.environ['E93_MF'] = str(N)
import gdn126s as GS, gdn187k as G7, gdn126 as G0, state98f as SF
import hook185 as H5
dev = 'cuda'; plan = torch.load('/SSD/actquant_rloop/E-0183/plans/HX1017.pt', map_location='cpu', weights_only=False)['plan']; K = V = 128; M = SF.M_PW
auto = json.load(open(os.environ['E126_AUTO'].rsplit(':', 1)[0]))[os.environ['E126_AUTO'].rsplit(':', 1)[1]]; PER = GS.per_from(auto)
g = torch.Generator(device=dev).manual_seed(5); Hk = 16


def mk_layer(j, n, Mq):
    bits = torch.as_tensor(plan[j][0]).int(); L = G0.Lay(bits, plan[j][1].float(), dev); Hh = bits.numel()
    d = dict(codes=torch.randint(0, 256, (n, L.NB), dtype=torch.uint8, device=dev, generator=g), aux=(torch.rand(n, L.NA, device=dev, generator=g) * 0.05 + 0.01).half(),
             qp=torch.randint(0, 120, (n, Mq, Hh, K), dtype=torch.uint8, device=dev, generator=g), qps=torch.rand(n, Mq, Hh, device=dev, generator=g) * 0.01 * (Mq > 1),
             qv=torch.randint(0, 120, (n, Mq, Hh, V), dtype=torch.uint8, device=dev, generator=g), qvs=torch.rand(n, Mq, Hh, device=dev, generator=g) * 0.01 * (Mq > 1))
    inp = dict(qc=torch.randn(n * Hk, K, device=dev, generator=g).bfloat16(), kc=torch.randn(n * Hk, K, device=dev, generator=g).bfloat16(), vc=torch.randn(n * Hh, V, device=dev, generator=g).bfloat16(),
               gc=-torch.rand(n * Hh, device=dev, generator=g) * 0.1, bc=torch.rand(n * Hh, device=dev, generator=g).bfloat16(), o=torch.empty(n * Hh, V, dtype=torch.bfloat16, device=dev),
               SS=torch.zeros(n, Hh, K, V, device=dev))
    return j, L, d, inp, Hh


def pend_buf(n, S, Hh, q):
    return dict(pk=torch.zeros(n, S, Hk, K, dtype=torch.bfloat16, device=dev), pg=torch.zeros(n, S, Hh, device=dev), pb=torch.zeros(n, S, Hh, dtype=torch.bfloat16, device=dev),
                prc=torch.zeros(n, S, Hh, K, dtype=torch.uint8, device=dev), prs=torch.zeros(n, S, Hh, device=dev), pvc=torch.zeros(n, S, Hh, V, dtype=torch.uint8, device=dev),
                pvs=torch.zeros(n, S, Hh, device=dev, dtype=torch.float16 if q else torch.float32))


def timed(fn):
    ts = []
    for rep in range(R + 3):
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True); e0.record(); fn(); e1.record(); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1))
    ts = sorted(ts[3:]); return ts[len(ts) // 2]


res = dict(N=N, R=R)
TT = torch.full((N,), 300, dtype=torch.int32, device=dev); SB = TT
# ---- kernel-level G1: step7(npend 0, enc 1) == deployed, bitwise (o, codes, aux, queue, scratch)
g1 = []
for j in range(24):
    _, L, d, inp, Hh = mk_layer(j, 8, M); d2 = {k: v.clone() for k, v in d.items()}; o2 = inp['o'].clone(); S2 = inp['SS'].clone()
    kw = dict(dm=1, tt=TT[:8], sb=SB[:8], ly=j)
    GS.step(inp['qc'], inp['kc'], inp['vc'], inp['gc'], inp['bc'], inp['o'], L, d, inp['SS'], L.xcls, 1, 8, Hh, Hk, K, V, M, NW=4, per=PER, chk=True, **kw)
    G7.step7(inp['qc'], inp['kc'], inp['vc'], inp['gc'], inp['bc'], o2, L, d2, S2, L.xcls, 1, 8, Hh, Hk, K, V, M, pend_buf(8, 3, Hh, 0), 0, 0, 1, per=PER, chk=True, **kw)
    g1.append(int(sum(int((d[k] != d2[k]).sum()) for k in d) + int((inp['o'] != o2).sum()) + int((inp['SS'] != S2).sum())))
res['G1_kernel_differ_per_layer'] = g1; print('G1', g1, flush=True)
# ---- deployed one-step check (gdn126s.step, CHK): X == A dec_O(TT - 1) + r0 v0^T, queue == torch fp8 arithmetic, per width class
import hook187 as HK7
dchk = {}
for j in (0, 12, 23):
    _, L, d, inp, Hh = mk_layer(j, 4, M); n = 4; REP = Hh // Hk; TTd = torch.full((n,), 300, dtype=torch.int32, device=dev); ia = torch.arange(n, device=dev)
    x0 = H5.dec_O(L, d, ia, TTd - 1, j); qp0, qps0, qv0, qvs0 = d['qp'].clone(), d['qps'].clone(), d['qv'].clone(), d['qvs'].clone()
    o = torch.empty(n * Hh, V, dtype=torch.bfloat16, device=dev); SS = torch.zeros(n, Hh, K, V, device=dev)
    GS.step(inp['qc'][:n * Hk], inp['kc'][:n * Hk], inp['vc'][:n * Hh], inp['gc'][:n * Hh], inp['bc'][:n * Hh], o, L, d, SS, L.xcls, 1, n, Hh, Hk, K, V, M, NW=4, per=PER, chk=True, dm=1, tt=TTd, sb=TTd, ly=j)
    k = H5.l2n(inp['kc'][:n * Hk].view(n, Hk, K).float()).repeat_interleave(REP, 1); a = inp['gc'][:n * Hh].view(n, Hh).float().exp(); be = inp['bc'][:n * Hh].view(n, Hh).float()
    Pq = SF.fp8_vals(qp0, qps0); Vq = SF.fp8_vals(qv0, qvs0)
    Ap = a[:, None, :, None] * (Pq - (be[..., None] * k)[:, None] * (k[:, None] * Pq).sum(-1, keepdim=True)); Rc, Rs = HK7.fp8_rows(Ap); Rv = HK7.fp8_val(Rc, Rs)
    om = H5.apply_A(x0, k, a, be) + Rv[:, 0, :, :, None] * Vq[:, 0, :, None, :]
    per_head = ((SS - om).pow(2).sum((-2, -1)) / om.pow(2).sum((-2, -1))).sqrt()          # [n, H]
    dchk[j] = dict(bits=[int(b) for b in L.bits], X_rel_by_head=per_head.max(0).values.tolist(), qp_differ=int((Rc[:, 1:].view(torch.uint8) != d['qp'][:, :-1]).sum()),
                   qps_differ=int((Rs[:, 1:] != d['qps'][:, :-1]).sum()), qps_maxrel=float(((Rs[:, 1:] - d['qps'][:, :-1]).abs() / d['qps'][:, :-1].abs().clamp_min(1e-30)).max()))
    print('deployed check', j, {kk: (vv if kk != 'X_rel_by_head' else sorted(zip(vv, dchk[j]['bits']))[-4:]) for kk, vv in dchk[j].items() if kk != 'bits'}, flush=True)
res['deployed_check'] = dchk
# ---- parity of the deferred kernel vs a torch replay (layer 12 of HX1017: 2/3/4/... widths, 4 rows, p = 4)
j = 12; _, L, d, inp, Hh = mk_layer(j, 4, M); n = 4; P4 = pend_buf(n, 3, Hh, 0); REP = Hh // Hk
TTp = torch.full((n,), 300, dtype=torch.int32, device=dev)
ia = torch.arange(n, device=dev); Oex = H5.dec_O(L, d, ia, TTp - 1, j)                  # checkpoint as the kernel decodes it
par = []
for i in range(4):
    st = dict(qc=torch.randn(n * Hk, K, device=dev, generator=g).bfloat16(), kc=torch.randn(n * Hk, K, device=dev, generator=g).bfloat16(), vc=torch.randn(n * Hh, V, device=dev, generator=g).bfloat16(),
              gc=-torch.rand(n * Hh, device=dev, generator=g) * 0.1, bc=torch.rand(n * Hh, device=dev, generator=g).bfloat16())
    qp0, qps0, qv0, qvs0 = d['qp'].clone(), d['qps'].clone(), d['qv'].clone(), d['qvs'].clone()
    o = torch.empty(n * Hh, V, dtype=torch.bfloat16, device=dev); SS = torch.zeros(n, Hh, K, V, device=dev)
    G7.step7(st['qc'], st['kc'], st['vc'], st['gc'], st['bc'], o, L, d, SS, L.xcls, 1, n, Hh, Hk, K, V, M, P4, i, i, int(i == 3), per=PER, chk=True, dm=1, tt=TTp, sb=TTp, ly=j)
    # torch reference (deployed arithmetic on the exact matrix Oex; queue = the kernel's queue before this step)
    q = H5.l2n(st['qc'].view(n, Hk, K).float()) * K ** -0.5; k = H5.l2n(st['kc'].view(n, Hk, K).float()); qh, kh = q.repeat_interleave(REP, 1), k.repeat_interleave(REP, 1)
    a = st['gc'].view(n, Hh).float().exp(); be = st['bc'].view(n, Hh).float(); v = st['vc'].view(n, Hh, V).float()
    Pq = SF.fp8_vals(qp0, qps0); Vq = SF.fp8_vals(qv0, qvs0)                                # [n, M, H, *]
    S_ = Oex + torch.einsum('nmhk,nmhv->nhkv', Pq, Vq)
    delta = (v - a[..., None] * torch.einsum('nhk,nhkv->nhv', kh, S_)) * be[..., None]
    o_ref = torch.einsum('nhk,nhkv->nhv', qh, a[..., None, None] * S_ + kh[..., :, None] * delta[..., None, :])
    Ap = a[:, None, :, None] * (Pq - (be[..., None] * kh)[:, None] * (kh[:, None] * Pq).sum(-1, keepdim=True))
    amax = Ap.abs().amax(-1); s8 = amax / 448.0; safe = torch.where(s8 > 0, s8, torch.ones_like(s8)); Rv = (Ap / safe[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn).float() * torch.where(s8 > 0, safe, 0 * safe)[..., None]
    o_ref = o_ref + torch.einsum('nmh,nmhv->nhv', ((Rv - Ap) * qh[:, None]).sum(-1), Vq)
    Oex = H5.apply_A(Oex, kh, a, be) + Rv[:, 0, :, :, None] * Vq[:, 0, :, None, :]
    rec = dict(i=i, o_rel=float((o.view(n, Hh, V).float() - o_ref).norm() / o_ref.norm()))
    if i == 3: rec['Oprime_rel'] = float((SS - Oex).norm() / Oex.norm())
    par.append(rec); print('parity', rec, flush=True)
res['parity_p4'] = par
# ---- timing
LD = [mk_layer(j, N, M) for j in range(24)]; LQ = [mk_layer(j, N, 1) for j in range(24)]
PD = [pend_buf(N, 3, Hh, 0) for (_, _, _, _, Hh) in LD]; PQ = [pend_buf(N, 8, Hh, 1) for (_, _, _, _, Hh) in LQ]


def dep(LS, Mq, qsh=1):
    def f():
        for j, L, d, inp, Hh in LS:
            GS.step(inp['qc'], inp['kc'], inp['vc'], inp['gc'], inp['bc'], inp['o'], L, d, inp['SS'], L.xcls, 1, N, Hh, Hk, K, V, Mq, NW=4, per=PER, qsh=qsh, dm=1, tt=TT, sb=SB, ly=j)
    return f


def dfr(LS, PS, Mq, npend, enc, noq, slot):
    def f():
        for (j, L, d, inp, Hh), pb in zip(LS, PS):
            G7.step7(inp['qc'], inp['kc'], inp['vc'], inp['gc'], inp['bc'], inp['o'], L, d, inp['SS'], L.xcls, 1, N, Hh, Hk, K, V, Mq, pb, npend, slot, enc, noq=noq, per=PER,
                     qsh=0 if noq else 1, dm=1, tt=TT, sb=SB, ly=j)
    return f


tm = {}
for rep in range(2):
    tm.setdefault('deployed', []).append(timed(dep(LD, M)))
    tm.setdefault('noqueue_p1', []).append(timed(dep(LQ, 1, qsh=0)))
    tm.setdefault('step7_p1', []).append(timed(dfr(LD, PD, M, 0, 1, 0, 0)))
    tm.setdefault('D4_cycle', []).append([timed(dfr(LD, PD, M, i, int(i == 3), 0, min(i, 2))) for i in range(4)])
    tm.setdefault('Q9_cycle', []).append([timed(dfr(LQ, PQ, 1, i, int(i == 8), 1, min(i, 7))) for i in range(9)])
    print(rep, {k: v[-1] for k, v in tm.items()}, flush=True)
res['ms_24layer'] = tm
dep_ms = sorted(tm['deployed'])[0]
D4 = min(sum(c) / 4 for c in tm['D4_cycle']); Q9 = min(sum(c) / 9 for c in tm['Q9_cycle'])
STEP = 43.4      # E-0169 measured decode step at 256 rows (E-0170 p1 item 5), ms
res['summary'] = dict(deployed_ms=dep_ms, D4_mean_ms=D4, Q9_mean_ms=Q9, D4_kernel_rel=D4 / dep_ms - 1, Q9_kernel_rel=Q9 / dep_ms - 1,
                      D4_step_rel=(D4 - dep_ms) / STEP, Q9_step_rel=(Q9 - dep_ms) / STEP, step_ref_ms=STEP, gpu=torch.cuda.get_device_name())
print(json.dumps(res['summary']), flush=True)
json.dump(res, open(out, 'w'), indent=1)
