"""E-0190 stage 5 recorder = E-0187 rec187.py (imported, unchanged) + the two tensors it lacks and the two weights the delivered output needs. Nothing the engine computes is changed.
Added per recorded row (same window steps i, same rows): inputs['z'] [T, NL, H, V] = the gate input of Qwen3_5RMSNormGated (in_proj_z of the layer's hidden states) and
inputs['x'] [T, NL, H, V] = the other argument of the same call = the engine's GDN kernel output (the delivered read, before norm), both in the engine's dtype.
Taken by a forward_pre_hook on each GatedDeltaNet's .norm, right after that layer's kernel step (the step announces which (row, i) are in their window).
Once per job: <out>.gdnw.pt = {j: W = out_proj as a dense [2560, 4096] matrix (from out_proj(identity), so whatever weight form the engine runs), nw = norm.weight [128], eps}.
usage (env187.sh, as rec187): rec190w.py --spec job.json --out out.jsonl --no-graph   (E93_MF = rows; E187R_ROWS etc. as rec187)"""
import os, sys, argparse
import torch
STORE = {}; V = 128


def patch_recorder(R7):
    step0, save0 = R7.Recorder.step, R7.Recorder.save

    def step(s, hook, j, qc, kc, vc, gc, bc, L, d, l2, m, te_all, inner):
        if not hasattr(s, 'pend'): s.pend = {}
        s.pend[j] = [(r, hook.n[r] - R['t0']) for r, R in s.rows.items() if r in hook.live and 0 <= hook.n[r] - R['t0'] < R['T']]
        step0(s, hook, j, qc, kc, vc, gc, bc, L, d, l2, m, te_all, inner)

    def save(s, out, info):
        for r, R in s.rows.items():
            if R['buf'] is None: continue
            assert 'zseen' in R['buf'], ('rec190w: the norm hook never fired for a recorded row', R['rid'])
            zs = R['buf'].pop('zseen'); assert bool(zs.all()), ('rec190w: missing (step, layer) entries of z / x', R['rid'], int((~zs).sum()))
        save0(s, out, info)
    R7.Recorder.step, R7.Recorder.save = step, save


def on_norm(R7, mod, j, x, z, store):
    rec = getattr(R7, 'REC', None)
    if rec is None: return
    act = getattr(rec, 'pend', {}).pop(j, None)
    if not act: return
    H = rec.H; assert x.shape == z.shape and x.shape[-1] == V and x.shape[0] % H == 0, (tuple(x.shape), tuple(z.shape))
    xr, zr = x.detach().reshape(-1, H, V), z.detach().reshape(-1, H, V)
    if j not in store:
        with torch.no_grad():
            y = mod.out_proj(torch.eye(H * V, dtype=x.dtype, device=x.device)); y = y[0] if isinstance(y, tuple) else y
        store[j] = dict(W=y.T.contiguous().float().cpu(), nw=mod.norm.weight.detach().float().cpu().clone(), eps=float(mod.norm.variance_epsilon))
    for r, i in act:
        B = rec.rows[r]['buf']; T = rec.rows[r]['T']
        if 'z' not in B:
            B['z'] = torch.zeros(T, rec.NL, H, V, dtype=z.dtype, device=rec.dev); B['x'] = torch.zeros(T, rec.NL, H, V, dtype=x.dtype, device=rec.dev); B['zseen'] = torch.zeros(T, rec.NL, dtype=torch.bool)
        B['z'][i, j] = zr[r].to(rec.dev); B['x'][i, j] = xr[r].to(rec.dev); B['zseen'][i, j] = True


def register(model, R7, store=STORE, nl=24, cls='Qwen3_5GatedDeltaNet'):
    mods = sorted((m for m in model.modules() if type(m).__name__ == cls), key=lambda m: m.layer_idx)
    assert len(mods) == nl, ('rec190w: GatedDeltaNet modules', len(mods))
    for j, m in enumerate(mods):
        m.norm.register_forward_pre_hook(lambda _n, args, j=j, m=m: on_norm(R7, m, j, args[0], args[1], store))


def main():
    p = argparse.ArgumentParser(); p.add_argument('--out', required=True); a, _ = p.parse_known_args()
    import rec187 as R7
    patch_recorder(R7)
    import br187
    load0 = br187.lib97.load

    def load(*x, **k):
        o = load0(*x, **k); register(o[0], R7); return o
    br187.lib97.load = load
    R7.main()
    assert len(STORE) == 24, ('rec190w: weights captured for layers', sorted(STORE))
    torch.save(STORE, a.out + '.gdnw.pt'); print(f'[rec190w] wrote {a.out}.gdnw.pt', flush=True)


if __name__ == '__main__': main()
