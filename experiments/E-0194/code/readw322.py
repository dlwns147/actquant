"""readw322.py (host, numpy; owed 24): W (GGA+PW's head order) over G (our price) on Qwen3.5-4B real gradual queues, cap .50, N4 ("4K") and N8 ("8K"). KL(exact state || row) a token (column kl_pq of .sxe.npz), summed
from G's first cut to G's end (min with the class limit) on the 8 texts of mkw322.py. W from q179c50V_w322_1, G from the file (q179c50V_fQ1..8, step 317 e, same driver and engine; another batch size).
W / G = ratio of sums over texts, 95 % by bootstrap over texts; also texts above 1, by task, by quarter of each text's summed span.
DIFFERS FROM NEMOTRON'S G2: there the head cost is Eq. 8 summed over OUR folds of our codec on our priced texts (hy322b.py); here it is GGA+PW's OWN calibration (calib152.npz: their STEP-fitted codec, one rounding of 64
snapshots from 32 WikiText-2 texts of 2,048 tokens, BF16). Only the order of state heads differs from G; schedule and KV cuts are G's.
FROZEN RULE (12-31 06:31, before any output), a setting = a class: W / G > 1 with the interval above 1 = our state-head price beats GGA's on Qwen in that setting; interval holding 1 = tied, told as tied;
below 1 = GGA's is better. Lead's forecast: 1.0 to 1.3, larger at 8K. All 8 texts are zebra puzzles: no word on other tasks. KL on given texts, not answers.
CHECKS printed first: the exact row against itself is 0; the repeated G row of the new run against the same row on file (8 rows, 4 a class): tokens, ratio of sums, largest 128-token difference. A ratio off 1 by more
than .01 is told beside the verdict, and W / G-of-the-same-run on those 4 texts a class is printed beside it. 128-token means above 10 x the arms' median and .05 nats are listed (read317e.py's JUMP check).
usage: readw322.py [--new NAME.sxe.npz]   (--new: another file in place of the new run's, for a test of this reader)"""
import argparse, json, os, numpy as np, pairsx as P

HERE = os.path.dirname(os.path.abspath(__file__))
NAME = 'q179c50V_w322_1'
CLS = dict(N4='4K', N8='8K')


def kl(f):
    z = np.load(f)
    assert z['COL'][2] == 'kl_pq'
    return {k: z[k][:, 2].astype(float) for k in z.files if k != 'COL'}


def ratio(x, y):
    """x = G, y = W, one number a text -> W / G and its 95 %"""
    x, y = np.array(x), np.array(y)
    i = np.random.default_rng(0).integers(0, len(x), (20000, len(x)))
    return (y.sum() / x.sum(), *np.quantile(y[i].sum(1) / x[i].sum(1), [.025, .975]))


def main(new):
    spec = json.load(open(f'/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/{NAME}.json'))
    info = json.load(open(os.path.join(HERE, '..', 'info322w.json')))
    N = kl(new or f'{P.D}{NAME}.jsonl.sxe.npz')
    batch = {}
    for b in range(1, 9):
        for x in json.load(open(f'/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/q179c50V_fQ{b}.json'))['rows']:
            batch[x['group']] = b
    R = {}
    for x in spec['rows']:
        a = x['meta']['arm'][len('s300g'):]
        R.setdefault(x['group'], {})[a] = x
        assert x['rid'] in N, ('row not in the run', x['rid'])
    texts = sorted(R)
    old = {g: kl(f'{P.D}q179c50V_fQ{batch[g]}.jsonl.sxe.npz') for g in texts}
    print(f'texts {len(texts)}; exact row against itself, largest KL of a token: {max(N[R[g]["E"]["rid"]].max() for g in texts):.2e}')
    res, off = {}, False
    for cl, nm in CLS.items():
        M, same = [], []
        for g in texts:
            gr, wr = f'{g}_300gG{cl}_50#1', f'{g}_300gW{cl}_50#1'
            e, t = info[wr]      # = G's entry (mkw322.py copies it); G's own is written here for the repeated rows only
            assert info.get(gr, [e, t]) == [e, t]
            end = min(e, P.LIM[cl])
            G, W = old[g][gr], N[wr]
            assert min(len(G), len(W)) >= end > t, ('a row is shorter than the span', gr, len(G), len(W), t, end)
            M.append((g, R[g][f'W{cl}_50']['meta']['task'], G[t:end], W[t:end]))
            if f'G{cl}_50' in R[g]:
                H = N[gr][t:end]
                d = max(abs(H[i:i + 128].mean() - G[t:end][i:i + 128].mean()) for i in range(0, len(H), 128))
                same.append((g, G[t:end].sum(), H.sum(), W[t:end].sum(), d))
        r = sum(s[2] for s in same) / sum(s[1] for s in same)
        each = [s[2] / s[1] for s in same]
        off |= max(abs(v - 1) for v in each) > .01
        print(f'CHECK {cl}: repeated G / G on file, {len(same)} texts: {r:.5f}, a text [{min(each):.5f}, {max(each):.5f}], largest 128-token difference {max(s[4] for s in same):.2e} nats a token; '
              f'W / repeated G of the same run on these texts {sum(s[3] for s in same) / sum(s[2] for s in same):.3f} (against G on file {sum(s[3] for s in same) / sum(s[1] for s in same):.3f})')
        n = max(len(m[2]) // 128 for m in M)
        for i in range(n):
            v = {(m[0], a): m[k][128 * i:128 * i + 128].mean() for m in M for a, k in (('G', 2), ('W', 3)) if len(m[k]) >= 128 * i + 128}
            md = np.median(list(v.values()))
            if len(v) >= 8:
                for (g, a), y in v.items():
                    if y > 10 * md and y > .05:
                        print(f'JUMP {cl} {a} {g} block {i}: {y:.3f} against median {md:.4f} nats a token')
        res[cl] = M
    for cl, nm in CLS.items():
        M = res[cl]
        x, y = [m[2].sum() for m in M], [m[3].sum() for m in M]
        v, lo, hi = ratio(x, y)
        per = [b / a for a, b in zip(x, y)]
        word = 'OUR PRICE BEATS GGA\'S' if lo > 1 else 'GGA\'S IS BETTER' if hi < 1 else 'TIED'
        print(f'\n{nm} ({cl}) cap .50: W / G = {v:.3f} [{lo:.3f}, {hi:.3f}], texts above 1: {sum(p > 1 for p in per)} of {len(per)} -> {word}{" (repeat check off by more than .01, see CHECK)" if off else ""}')
        print('  by text:', ' '.join(f'{m[0]} {p:.3f}' for m, p in zip(M, per)))
        print(f'  KL a token, mean over texts: G {np.mean([m[2].mean() for m in M]):.4f}, W {np.mean([m[3].mean() for m in M]):.4f}')
        for task in sorted({m[1] for m in M}):
            i = [k for k, m in enumerate(M) if m[1] == task]
            print(f'  task {task}: {"%.3f [%.3f, %.3f]" % ratio([x[k] for k in i], [y[k] for k in i])}, {len(i)} texts')
        for q in range(4):
            cut = lambda s: s[len(s) * q // 4:len(s) * (q + 1) // 4].sum()
            a, b = [cut(m[2]) for m in M], [cut(m[3]) for m in M]
            print(f'  quarter {q + 1}: {"%.3f [%.3f, %.3f]" % ratio(a, b)}, above 1: {sum(j > i for i, j in zip(a, b))} of {len(a)}')


if __name__ == '__main__':
    q = argparse.ArgumentParser()
    q.add_argument('--new')
    main(q.parse_args().new)
