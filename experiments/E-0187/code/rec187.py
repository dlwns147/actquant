"""E-0187 step 3 recorder = br187 (unchanged, imported) + an in-process recorder of the per-head GDN kernel inputs, for the offline shadow
replay (replay187.py). Nothing the engine computes is changed: the recorder wraps ls126.step_ls AFTER hook187.install and only copies tensors.
Per recorded row (spec rows whose meta.arm is in E187R_ROWS, default 'R0,EX') and window step i = n - t_b, n in [t_b, t_b + W] (W + 1 steps, the
stage-1 window incl. its last write, = heads187 nst 257):
  q, k [T, NL, Hk, K] (the kernel's raw inputs, dtype as given: bf16; l2-normalisation and K^-1/2 are applied by the replay exactly as hook187),
  v [T, NL, H, V] (bf16), g [T, NL, H] (fp32 log-decay, a = exp g), b [T, NL, H] (beta, bf16)  -- ALL 768 value heads (cheap: ~100 MB / row)
  at i = 0 BEFORE the kernel (the window-start boundary):
    R rows (deployed, mode 1): O0 [NL, H, K, V] fp32 = the stored codes decoded with phase TT - 1 (hook185.dec_O, = hook187's checkpoint), the PW
        queue (qp, qps, qv, qvs per layer), TT0 = the row's encode count;
    EX rows (mode 0 after stopq): F0 [NL, H, K, V] = the fp32 slab = the exact-state initial value (deployed effective state at t_b);
  snapshots AFTER the kernel at window steps E187R_SNAP (default 0,1,2,8,64,128,256) for the heads in E187R_SNAPH (json list of [layer, head];
    default the frozen 96-head stratified sample results/heads187r.json): R rows: decoded stored O (phase = this step's encode count) + queue
    terms; EX rows: the fp32 slab. Used by replay187 --parity (replay arithmetic vs the engine).
  Q9 rows (review v4 (4), own-input Q9 parity; arm Q9 in E187R_ROWS): as EX (mode 0 after stopq): F0 = the f32 slab at i = 0 BEFORE the kernel
    and before hook187's boundary encode (which runs inside the wrapped step), TT0; snapshots = the Q row's f32 slab after the write (commit or
    pending applied by hook187 inside the wrapped step).
  per layer once: the plan widths L.bits [H] and codec weights L.w [H, K] (the replay's codec inputs), and the l2 flag.
Output: <out>.rec_<rid>.pt per recorded row (torch.save dict; CPU tensors). The usual br187 outputs (rows, heads.npz R0 stats vs the in-batch EX:
a determinism check against the stage-1 hx_*.heads.npz for the 55 validation histories) are written as before.
usage: rec187.py --spec job.json --out out.jsonl --no-graph   (env: env187.sh; E93_MF = rows; E187R_ROWS, E187R_SNAP, E187R_SNAPH optional)"""
import os, sys, json
import torch
import hook187 as HK7
import hook185 as H5

ROWS = set(os.environ.get('E187R_ROWS', 'R0,EX').split(','))
SNAP = [int(x) for x in os.environ.get('E187R_SNAP', '0,1,2,8,64,128,256').split(',') if x]
SNAPH = os.environ.get('E187R_SNAPH', '/SSD/actquant_rloop/E-0187/results/heads187r.json')
K = V = 128


class Recorder:
    def __init__(s, spec_rows, dev, NL, H, Hk, MF):
        s.dev, s.NL, s.H, s.Hk = dev, NL, H, Hk
        s.rows = {}                                  # slot -> dict(rid, kind, t0, T)
        for r, x in enumerate(spec_rows):
            m = x.get('meta', {})
            if m.get('arm') in ROWS:
                ak = (x.get('arm187') or {}); kind = 'EX' if m['arm'] == 'EX' else ('Q' if ak.get('kind') == 'Q' else 'R')
                assert kind == 'EX' or (kind == 'R' and ak.get('kind') == 'R') or (kind == 'Q' and int(ak.get('p', 0)) == 9), \
                    ('E-0187 rec: only deployed R rows, EX rows or Q9 rows are recorded', x['rid'])
                s.rows[r] = dict(rid=x['rid'], kind=kind, t0=int(x['t_b']), T=int(m['W']) + 1, buf=None, init={}, snap={})
        sh = json.load(open(SNAPH)) if os.path.exists(SNAPH) else []
        s.snaph = torch.tensor(sh, dtype=torch.long) if sh else torch.zeros(0, 2, dtype=torch.long)
        s.lay = {}

    def alloc(s, r, qc, vc, gc, bc):
        R = s.rows[r]; T, NL, H, Hk = R['T'], s.NL, s.H, s.Hk
        R['buf'] = dict(q=torch.zeros(T, NL, Hk, K, dtype=qc.dtype, device=s.dev), k=torch.zeros(T, NL, Hk, K, dtype=qc.dtype, device=s.dev),
                        v=torch.zeros(T, NL, H, V, dtype=vc.dtype, device=s.dev), g=torch.zeros(T, NL, H, dtype=gc.dtype, device=s.dev),
                        b=torch.zeros(T, NL, H, dtype=bc.dtype, device=s.dev), seen=torch.zeros(T, NL, dtype=torch.bool, device=s.dev))

    def step(s, hook, j, qc, kc, vc, gc, bc, L, d, l2, m, te_all, inner):
        act = []
        for r, R in s.rows.items():
            if r not in hook.live: continue
            i = hook.n[r] - R['t0']
            if 0 <= i < R['T']: act.append((r, i))
        if j not in s.lay: s.lay[j] = dict(bits=torch.tensor(list(L.bits), dtype=torch.int32), w=L.w.detach().float().cpu().clone(), l2=bool(l2))
        sel = s.snaph[s.snaph[:, 0] == j][:, 1].to(s.dev) if s.snaph.numel() else None
        for r, i in act:
            R = s.rows[r]
            if R['buf'] is None: s.alloc(r, qc, vc, gc, bc)
            B = R['buf']
            B['q'][i, j] = qc.view(m, s.Hk, K)[r]; B['k'][i, j] = kc.view(m, s.Hk, K)[r]; B['v'][i, j] = vc.view(m, s.H, V)[r]
            B['g'][i, j] = gc.view(m, s.H)[r]; B['b'][i, j] = bc.view(m, s.H)[r]; B['seen'][i, j] = True
            if i == 0:
                ia = torch.tensor([r], device=s.dev)
                if R['kind'] == 'R':
                    assert int(d['mode'][r]) == 1, ('E-0187 rec: R row not in mode 1 at t_b', R['rid'], j)
                    R['init'][j] = dict(O0=H5.dec_O(L, d, ia, te_all[[r]] - 1, j)[0].cpu(), qp=d['qp'][r].cpu().clone(), qps=d['qps'][r].cpu().clone(),
                                        qv=d['qv'][r].cpu().clone(), qvs=d['qvs'][r].cpu().clone(), TT0=int(te_all[r]))
                else:                                 # EX and Q9 rows: mode 0 after stopq; F0 = the deployed effective state BEFORE hook187's Q boundary encode
                    assert int(d['mode'][r]) == 0, ('E-0187 rec: EX / Q row not in mode 0 at t_b (stopq missing?)', R['rid'], j)
                    R['init'][j] = dict(F0=d['f32'][r].cpu().clone(), TT0=int(te_all[r]))
        inner()
        for r, i in act:
            R = s.rows[r]
            if i not in SNAP or sel is None or sel.numel() == 0: continue
            ia = torch.tensor([r], device=s.dev)
            if R['kind'] == 'R':
                O = H5.dec_O(L, d, ia, te_all[[r]], j)[0]; Q = hook._queue_terms(d, r)
                R['snap'].setdefault(i, {})[j] = dict(O=O[sel].cpu(), Seff=(O + Q)[sel].cpu(), te=int(te_all[r]))
            else:
                R['snap'].setdefault(i, {})[j] = dict(F=d['f32'][r][sel].cpu())

    def save(s, out, info):
        for r, R in s.rows.items():
            if R['buf'] is None: print(f'[rec187] row {R["rid"]} never entered its window', flush=True); continue
            B = R['buf']; seen = B.pop('seen').cpu()
            assert bool(seen.all()), ('E-0187 rec: missing (step, layer) entries', R['rid'], int((~seen).sum()))
            assert len(R['init']) == s.NL, ('E-0187 rec: init missing layers', R['rid'], sorted(R['init']))
            z = dict(rid=R['rid'], kind=R['kind'], t0=R['t0'], T=R['T'], NL=s.NL, H=s.H, Hk=s.Hk, snap_heads=s.snaph, snap_steps=SNAP,
                     inputs={k_: v_.cpu() for k_, v_ in B.items()}, init=R['init'], snap=R['snap'], layers=s.lay, info=info)
            fn = f'{out}.rec_{R["rid"]}.pt'; torch.save(z, fn); print(f'[rec187] wrote {fn}', flush=True)


REC = None


def main():
    import argparse
    p = argparse.ArgumentParser(); p.add_argument('--spec', required=True); p.add_argument('--out', required=True); p.add_argument('--no-graph', action='store_true')
    p.add_argument('--stat-from', type=int, default=16); a, _ = p.parse_known_args()
    spec = json.load(open(a.spec))
    _install0 = HK7.install

    def install(hook, ls126, d170, GS):
        global REC
        _install0(hook, ls126, d170, GS)
        import engine98f as EF
        inner_step = ls126.step_ls
        REC = Recorder(spec['rows'], hook.dev, hook.NL, hook.H, hook.Hk, EF.MF)

        def rec_step(GS_, s_, j, qc, kc, vc, gc, bc, o, L, d, SS, l2, m, Hh, Hk, DK, DV, MM, NW, NWC, PER):
            te_all = d170.TT.clone()
            REC.step(hook, j, qc, kc, vc, gc, bc, L, d, l2, m, te_all,
                     lambda: inner_step(GS_, s_, j, qc, kc, vc, gc, bc, o, L, d, SS, l2, m, Hh, Hk, DK, DV, MM, NW, NWC, PER))
        ls126.step_ls = rec_step
    HK7.install = install
    import br187
    br187.main()
    assert REC is not None, 'E-0187 rec: hook never installed (spec has no arm187 rows?)'
    REC.save(a.out, dict(spec=os.path.basename(a.spec), plan=os.environ.get('E168_PLAN'), rows=sorted(R['rid'] for R in REC.rows.values()), snap_steps=SNAP))


if __name__ == '__main__': main()
