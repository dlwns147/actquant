"""E-0093 step 9 kernel test (no model): engine93s._attn_s vs engine93x._attn_packed on random packed buffers.
 - gap: max |new - old| / max |old| per (K bits, V bits), lens mixed (1 .. 16K), fp and packed parts;
 - invariance: row j alone (A = 1, other rows' data / lens changed) vs in the MF-row batch: bitwise;
 - speed: one layer, MF rows at ctx C, time per call (cuda events) and achieved KV bytes / s.
  python kunit93s.py --out <json>"""
import argparse, json, sys, os
import torch
import engine93x as X, engine93s as S
ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--ctx', default='1024,8192,16384'); a = ap.parse_args()
dev = 'cuda'; MF = X.MF; R, SINK = X.R, X.SINK; TM = 16896
g = torch.Generator(dev).manual_seed(93)


def make(kb, vb, B=MF, kg=128, vg=128):
    bf = dict(device=dev, dtype=torch.bfloat16)
    ri = lambda *sh: torch.randint(-2 ** 31, 2 ** 31 - 1, sh, device=dev, dtype=torch.int32, generator=g)
    rn = lambda *sh: torch.randn(*sh, generator=g, **{'device': dev}).to(torch.bfloat16)
    ru = lambda *sh: (torch.rand(*sh, generator=g, device=dev) * 0.1 + 0.01).to(torch.bfloat16)
    P = dict(TMAX=TM, kb=[kb], vb=[vb], kg=[kg], vg=[vg], fk=[-(-SINK // kg) * kg])
    P['Kq'] = [ri(B, 8, 128, TM // 128 * X.wpw(kb))]; P['Ks'] = [ru(B, 8, 128, TM // kg)]; P['Km'] = [rn(B, 8, 128, TM // kg) * 0.3]
    P['Vq'] = [ri(B, 8, TM, X.wpw(vb))]; P['Vs'] = [ru(B, 8, TM, 128 // vg)]; P['Vm'] = [rn(B, 8, TM, 128 // vg) * 0.3]
    P['Ksk'] = [rn(B, 8, R, 128)]; P['Krg'] = [rn(B, 8, R, 128)]; P['Vsk'] = [rn(B, 8, 16, 128)]; P['Vrg'] = [rn(B, 8, 2 * R, 128)]
    return P


def old(q, qr, ln, P, nch):
    o1, o2 = X.attn_decode_packed(q, qr, ln, P, 0, nch); return torch.stack([o1, o2], 2)


def new(q, qr, ln, P, nch):
    return S.attn_decode_s(q.contiguous(), qr.contiguous(), ln, P, 0, nch).clone()


res = dict(gap=[], inv=[], speed=[])
for kb, vb in ((2, 2), (3, 3), (4, 4), (8, 2), (2, 8), (4, 3)):
    P = make(kb, vb); nch = TM // X.CH
    q = torch.randn(MF, 32, 128, generator=g, device=dev).to(torch.bfloat16); qr = q.float() @ X.hadamard_ if hasattr(X, 'hadamard_') else torch.randn(MF, 32, 128, generator=g, device=dev)
    ln = torch.tensor([1, 7, 8, 9, 100, 127, 128, 129, 130, 255, 256, 257, 300, 511, 512, 513, 1000, 1023, 1024, 2047, 4095, 4096, 5000, 8191,
                       8192, 9999, 12000, 15000, 16000, 16383, 16500, TM - 2][:MF], device=dev, dtype=torch.int32)
    yo, yn = old(q, qr, ln, P, nch), new(q, qr, ln, P, nch)
    d = (yo - yn).abs(); sc = yo.abs().amax()
    res['gap'].append(dict(kb=kb, vb=vb, max_abs=float(d.max()), max_rel_to_absmax=float(d.max() / sc), nan_new=bool(torch.isnan(yn).any()),
                           per_len_max_abs={int(n): float(d[i].max()) for i, n in enumerate(ln.tolist())}))
    # invariance: row j alone and with the other rows changed
    ok = True
    for j in (0, 5, 17, 31):
        Pj = {k: (v if not isinstance(v, list) or not torch.is_tensor(v[0]) else [v[0][j:j + 1].clone()]) for k, v in P.items()}
        y1 = new(q[j:j + 1], qr[j:j + 1], ln[j:j + 1], Pj, nch)
        ok &= torch.equal(y1[0], yn[j])
    P2 = make(kb, vb);
    for k in ('Kq', 'Ks', 'Km', 'Vq', 'Vs', 'Vm', 'Ksk', 'Krg', 'Vsk', 'Vrg'): P2[k][0][3] = P[k][0][3]
    ln2 = torch.randint(1, TM - 2, (MF,), device=dev, dtype=torch.int32, generator=g); ln2[3] = ln[3]
    q2 = torch.randn(MF, 32, 128, generator=g, device=dev).to(torch.bfloat16); q2[3] = q[3]; qr2 = torch.randn(MF, 32, 128, generator=g, device=dev); qr2[3] = qr[3]
    ok2 = torch.equal(new(q2, qr2, ln2, P2, nch)[3], yn[3])
    res['inv'].append(dict(kb=kb, vb=vb, alone_vs_batch_bitwise=bool(ok), other_rows_changed_bitwise=bool(ok2)))
    print('[k93s]', res['gap'][-1]['kb'], vb, res['gap'][-1]['max_abs'], res['gap'][-1]['max_rel_to_absmax'], res['inv'][-1], flush=True)
    if (kb, vb) not in ((2, 2), (3, 3), (4, 4)): continue
    for C in map(int, a.ctx.split(',')):
        lnC = torch.full((MF,), C, device=dev, dtype=torch.int32)
        byt = MF * 8 * C * (128 * kb / 8 + 128 * vb / 8 + 4 + 4)   # codes + K scale/min per token-channel group 128 + V scale/min
        for name, fn in (('old', old), ('new', new)):
            for _ in range(3): fn(q, qr, lnC, P, nch)
            e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True); torch.cuda.synchronize(); e0.record()
            for _ in range(20): fn(q, qr, lnC, P, nch)
            e1.record(); torch.cuda.synchronize(); t = e0.elapsed_time(e1) / 20 / 1e3
            res['speed'].append(dict(kernel=name, kb=kb, vb=vb, ctx=C, rows=MF, ms_per_layer=t * 1e3, GBps=byt / t / 1e9, ms_36_layers=36 * t * 1e3))
            print('[k93s]', res['speed'][-1], flush=True)
json.dump(res, open(a.out, 'w'), indent=1)
