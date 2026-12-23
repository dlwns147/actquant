"""brn191.py: step 6 (review 1223-1545 D1): every plan's OWN free text read by its own deployed state (row P) and by the exact state (row EX), full length. Every E191_EVERY (256) tokens, per text, layer, head: |S_P|^2, |S_EX|^2, <S_P, S_EX>, and the same for the oldest-content part (matrix) |M_P|^2, <M_P, S_EX>. OUT.norm.npz: nrm [samples, texts, layers, heads, 5] (nan after a text ended), t. env as br190.py"""
import os, sys, json
import br190 as BN, torch, numpy as np
B = BN.BR.B; arg = lambda n: sys.argv[sys.argv.index(n) + 1]; rows = json.load(open(arg('--spec')))['rows']; EV = int(os.environ.get('E191_EVERY', 256)); N = len(rows); O = []; TS = []; inst = BN.install
assert N % 2 == 0 and all(rows[i]['meta']['arm'] == 'P' and rows[i + 1]['meta']['arm'] == 'EX' and rows[i]['hist'] == rows[i + 1]['hist'] for i in range(0, N, 2))
def install():
    inst(); b0 = BN.EI.build
    def build(*a, **k):
        eng, ctx = b0(*a, **k); st0 = eng.step
        def step(sl, toks, m=None):
            lg = st0(sl, toks, m); live = [i for i in range(0, N, 2) if sl.items[i] is not None and sl.items[i + 1] is not None]; n = len(sl.items[live[0]]['_gen']) if live else -1
            if live and n % EV == 0:
                A = sl.state['S']; ss = eng.state_store; x = torch.full((N // 2, len(A), ss.lay[0].H, 5), float('nan'), device=eng.dev); li = torch.tensor(live, device=eng.dev); q = lambda a, b: (a.double() * b.double()).sum((-1, -2)).float()
                for z, (j, d) in enumerate(A.items()):
                    assert bool((d['mode'][li] == 2).all()) and bool((d['mode'][li + 1] == 0).all()); S = B.eff_state(ss, d, j, live); E = d['f32'][li + 1]; Q = sum(B.SF.fp8_vals(d['qp'][li, i], d['qps'][li, i])[..., :, None] * B.SF.fp8_vals(d['qv'][li, i], d['qvs'][li, i])[..., None, :] for i in range(B.SF.M_PW)); M = S - Q
                    x[li // 2, z] = torch.stack([q(S, S), q(E, E), q(S, E), q(M, M), q(M, E)], -1)
                O.append(x.cpu().numpy()); TS.append(n)
            return lg
        eng.step = step; return eng, ctx
    BN.EI.build = build
BN.install = install; BN.main()
np.savez_compressed(arg('--out') + '.norm.npz', nrm=np.stack(O), t=np.array(TS), text=np.array([rows[i]['meta']['text'] for i in range(0, N, 2)]), n_end=np.array([rows[i]['n_end'] for i in range(0, N, 2)]), src=rows[0]['meta']['src'])
print('[brn191] samples', len(TS), 'last token', TS[-1], flush=True)
