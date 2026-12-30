"""exact300.py (step 300 b): an EXACT-STATE row beside coded rows in the paired replay, so that the laws of R, X, F, G can be held against a state that was never coded after the prompt.
The row is the engine's own exact arm (meta.x, sched [[1, ['exact']]]; replay104.exact): prompt prefilled without requantization, then mode 0 in every layer = the FP32 launch of the deployed step (kern183._f32),
KV as R's (4 bit), no table. Nothing of the engine or of fill300.py is edited; on() wraps fill300.on():
 ok()      what is stored against the ledger: an exact row has at = 0, mode 0 in the first store, -1 in the others
 finish()  an exact row must have NO encode in any layer and head (the graph's own count). The count is recorded (OUT.s300e.npz), then set to the deployed number so that state159b's table of writes, which knows no
           exact row, passes; the '[s159] writes by the kernels' line includes those numbers
 probe     (E300_CHK=1) after every step: mode 0, codes and scales of the row untouched; for the first exact row, layers 0 and 7: a plain torch recurrence on the same k, v, g, beta, held against its f32 state"""
import os, sys, numpy as np, torch

LAYERS, STEPS = (0, 7), 400


def on(state, rows):
    import fill300
    fill300.on(state, rows)
    ex = [i for i, x in enumerate(rows) if x['meta'].get('x')]
    if not ex: return
    S, X = state, state.X
    CHK = os.environ.get('E300_CHK') == '1'
    X.ex, X.erid, X.old, X.tw, X.tm = {}, {}, {}, {}, {}
    X.est = dict(rowsteps=0, badmode=0, moved=0, twin=0, err=0.0, twinrow=None, caught=0)
    sync0, ok0, finish0, alloc0 = X.sync_rows, S.ok, S.finish, S.alloc

    def sync_rows(sl):
        for r, it in enumerate(sl.items):
            if it is None or it['x']['rid'] == X.erid.get(r): continue
            X.erid[r] = it['x']['rid']; X.ex[r] = bool(it['x']['meta'].get('x')); X.old.pop(r, None)
        sync0(sl)

    def uncoded(sl, r):
        P = S.stores(sl.state['S'])
        return all(not bool(X.at[j][r].any()) and int(P[0][1][j]['mode'][r]) == 0 and all(int(e[j]['mode'][r]) == -1 for _, e in P[1:]) for j in range(len(S.W.L)))

    def ok(sl, r, at):
        return uncoded(sl, r) if X.ex.get(r) else ok0(sl, r, at)

    def capture():
        """the inputs of layers 0 and 7 copied inside the step's graph, beside the FP32 launch that reads them"""
        import fuse300 as Z
        f0 = Z.Q.f32_launch

        def f32_launch(f32, inp, o, hl, mode, at, ks, l2, Hk, *a, **k):
            j = next((j for j in X.tw if at is X.at[j]), None)
            if j is not None:
                assert int(Hk) == 16
                for key, t in zip(('k', 'v', 'g', 'b'), inp[1:]): b = X.tw[j][key]; b.copy_(t.reshape(-1)[:b.numel()])
                X.tl2 = bool(l2); X.est['caught'] += 1
            return f0(f32, inp, o, hl, mode, at, ks, l2, Hk, *a, **k)
        Z.Q.f32_launch = f32_launch

    def alloc(ss, n):
        alloc0(ss, n)
        if CHK:
            for j in LAYERS: X.tw[j] = {key: torch.zeros(n * size, device=ss.dev) for key, size in (('k', 16 * 128), ('v', 32 * 128), ('g', 32), ('b', 32))}
            capture()

    def twin(st, r):
        E = X.est
        for j in LAYERS:
            now = st[j]['f32'][r]
            if j not in X.tm: X.tm[j] = now.clone(); continue
            b = X.tw[j]; k = b['k'][r * 2048:(r + 1) * 2048].view(16, 128)
            if X.tl2: k = k * (1.0 / torch.sqrt((k * k).sum(-1, keepdim=True) + 1e-6))
            k = k.repeat_interleave(2, 0); v = b['v'][r * 4096:(r + 1) * 4096].view(32, 128)
            M = X.tm[j] * torch.exp(b['g'][r * 32:(r + 1) * 32])[:, None, None]
            d = (v - torch.einsum('hk,hkv->hv', k, M)) * b['b'][r * 32:(r + 1) * 32, None]
            X.tm[j] = M = M + k[:, :, None] * d[:, None, :]
            E['err'] = max(E['err'], float((M - now).abs().max() / now.square().mean().sqrt().clamp_min(1e-30)))
            if j == LAYERS[0]: E['twin'] += 1

    @torch.no_grad()
    def eprobe(sl, live):
        st = sl.state['S']; E = X.est
        for r in live:
            if not X.ex.get(r) or sl.items[r] is None or sl.items[r]['x']['rid'] != X.erid[r]: continue
            E['rowsteps'] += 1; E['badmode'] += not uncoded(sl, r)
            now = torch.cat([S.raw(st[j][q][r]).reshape(-1).view(torch.uint8) for j in range(len(S.W.L)) for q in ('codes', 'aux')])
            if r in X.old: E['moved'] += not torch.equal(now, X.old[r])
            X.old[r] = now.clone()
            if E['twinrow'] is None: E['twinrow'] = X.erid[r]
            if E['twinrow'] == X.erid[r] and E['twin'] < STEPS: twin(st, r)

    def finish(out, p, la, want, path, kwant):
        C = S.C; enc = []; E = X.est
        for r in ex:
            enc.append(float(sum(C.CS[j][1][r, :, 0].sum() for j in C.CS)))
            for j in C.CS: C.CS[j][1][r, :, 0] = float(la[r] - p[r])
        bad = finish0(out, p, la, want, path, kwant)
        np.savez(out + '.s300e.npz', rids=[rows[r]['rid'] for r in ex], encodes=np.array(enc), **{k: np.array(v if v is not None else '') for k, v in E.items()})
        print(f'[s300e] exact rows {len(ex)}: encodes after the prompt {int(sum(enc))} (writes counted by the graph, all layers and heads)'
              + (f'; looked at {E["rowsteps"]} row-steps, not mode 0 {E["badmode"]}, codes moved {E["moved"]}; torch recurrence on layers {LAYERS} of {E["twinrow"]}: {E["twin"]} steps, largest |difference| / rms of the state {E["err"]:.2e}' if CHK else ''), flush=True)
        if any(enc): bad.append(('an exact row was encoded', enc))
        if CHK and not (E['rowsteps'] and not E['badmode'] and not E['moved'] and E['twin'] >= 200 and E['err'] < 1e-3): bad.append(('exact row checks', E))
        return bad

    X.sync_rows, S.ok, S.finish, S.alloc, X.eprobe = sync_rows, ok, finish, alloc, eprobe
    print(f'[s300e] {len(ex)} of {len(rows)} rows keep the exact state (FP32, never coded after the prompt)', flush=True)
