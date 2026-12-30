"""test300r.py (container, GPU, no model; k300r.sh s300r runs it; step 300): a FOLD of the fill rule in the rivals' codec (fillr300.py: kern300 with dm = 0, lam = 0) against the engine's OWN nearest write (GS.step, msel = 1), per width.
Set up as test207.py (read here, not edited), one layer, same codes and same write on both sides. Ours is given 8 pending writes that change nothing (decay 1, gain 0), so its fold encodes exactly the target of their one write:
codes and scales must agree but for the FP32 order of the recurrence. 'control': the codes before the write must differ from the codes after it"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); _t = open(os.path.join(HERE, 'test207.py')).read(); _a, _b = "_f=os.path.join(HERE,'gpu183.py')", "def mix(m,n):"
assert _t.count(_a) == 1 and _t.count(_b) == 1; _t = _t[_t.index(_a):_t.index(_b)]
import torch
exec(compile(_t, os.path.join(HERE, 'test207.py'), 'exec'), globals())
import fillr300


def run(m=6):
    gate(True); A, _ = setup(m, 1); A.use(); inp = inputs(m, 7); d170.DM = 0; ok = True
    raw_ = lambda t: t.contiguous().reshape(-1).view(torch.uint8)
    for k in range(6):
        L, d0 = A.lay[0][k], A.d[0][k]
        def side():
            d = {q: t.clone() for q, t in d0.items()}
            for q in ('qp', 'qps', 'qv', 'qvs'): d[q].zero_()
            d['mode'] = torch.ones(m, dtype=torch.int32, device=dev); return d
        d, e = side(), side(); o1 = z(m * H, 128, t=torch.bfloat16); o2 = z(m * H, 128, t=torch.bfloat16)
        GS.step(*inp, o1, L, d, A.SS, L.xcls, True, m, H, Hk, 128, 128, 8, NW=4, nw={}, per=PER, mode=d['mode'], msel=1)
        fillr300.ST.clear(); fillr300.ST['NL'] = 1; fillr300.ring(1, m, H, dev); fillr300.ST['F'][0]['fn'].fill_(8); fillr300.ST['tt'].fill_(100)
        fillr300.write(0, L, e, inp, o2, e['mode'], PER, True, Hk); torch.cuda.synchronize()
        folds = int(fillr300.ST['F'][0]['fc'].sum())
        diff = float((raw_(e['codes']) != raw_(d['codes'])).float().mean()); moved = float((raw_(d0['codes']) != raw_(d['codes'])).float().mean())
        a, b = e['aux'].view(torch.float16).float(), d['aux'].view(torch.float16).float(); sc = float(((a - b).abs() / b.abs().clamp_min(1e-20)).quantile(.999) if a.numel() < 1 << 24 else ((a - b).abs() / b.abs().clamp_min(1e-20)).max())
        out = float((o2.float() - o1.float()).norm() / o1.float().norm())
        good = folds == m * H and diff < .02 and moved > 5 * diff and sc < .02 and out < .02; ok = ok and good
        print(f"[test300r] widths {sorted(set(L.bits.tolist()))}: heads folded {folds} of {m * H}; bytes of codes that differ from their write {diff:.2g} (the write moved {moved:.2g}), scales relative {sc:.2g}, output relative {out:.2g}: {'ok' if good else 'NOT'}", flush=True)
    return ok


if __name__ == '__main__':
    print(torch.cuda.get_device_name(), flush=True); ok = run()
    print('test300r unit', 'PASS' if ok else 'FAIL'); sys.exit(not ok)
