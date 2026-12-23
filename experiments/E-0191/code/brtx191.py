"""brt191.py: E-0190 br190.py (imported) + a per-token record of every row: raw log p(</think>), raw log mass of the cue set C and neutral set N, their masses in r after the sampler's filter, h, entropy, top-20 ids and log p. OUT.tok.npz, arrays [rows, tokens]; column n = prediction of token n (n >= 1). br191 / mix191 / cue191 law. env as br190.py"""
import sys, json
import br190 as BN, torch, numpy as np, mix191 as MX
arg = lambda n: sys.argv[sys.argv.index(n) + 1]; rows = json.load(open(arg('--spec')))['rows']; S = json.load(open('/SSD/actquant_rloop/E-0191/specs/sets.json')); TE = 248069; NT = max(x['n_end'] for x in rows); R = len(rows)
W = np.full((R, NT, 7), np.nan, np.float32); I = np.zeros((R, NT, 20), np.int32); LP = np.full((R, NT, 20), np.nan, np.float16); inst = BN.install
def install():
    inst(); b0 = BN.EI.build
    def build(*a, **k):
        eng, ctx = b0(*a, **k); st0 = eng.step; C, N = (torch.tensor(S[q], device=eng.dev) for q in 'CN')
        def step(sl, toks, m=None):
            live = [(r, len(it['_gen'])) for r, it in enumerate(sl.items) if it]; lg = st0(sl, toks, m); L = lg.float().reshape(-1, lg.shape[-1])[:R]; q = torch.log_softmax(L, -1); ids, pv, h, ri, rv, e = MX.split(L, TE)
            v = torch.stack([q[:, TE], q[:, C].logsumexp(-1), q[:, N].logsumexp(-1), (rv * torch.isin(ri, C)).sum(-1).float(), (rv * torch.isin(ri, N)).sum(-1).float(), h.float(), -(q.exp() * q).sum(-1)], 1).cpu().numpy(); t = q.topk(20, -1); i, l = t.indices.cpu().numpy(), t.values.cpu().numpy()
            for r, n in live:
                if n < NT: W[r, n] = v[r]; I[r, n] = i[r]; LP[r, n] = l[r]
            return lg
        eng.step = step; return eng, ctx
    BN.EI.build = build
BN.install = install; BN.main()
np.savez_compressed(arg('--out') + '.tok.npz', W=W, ids=I, lp=LP, rid=np.array([x['rid'] for x in rows]), arm=np.array([x['meta']['arm'] for x in rows]), src=np.array([x['meta']['src'] for x in rows]), text=np.array([x['meta']['text'] for x in rows]), gen=np.array([(x['hist'] + [-1] * NT)[:NT] for x in rows], np.int32), n_end=np.array([x['n_end'] for x in rows]))
print('[brt191] missing', sum(int(np.isnan(W[r, 1:x['n_end'], 0]).sum()) for r, x in enumerate(rows)), flush=True)
