"""tok190.py: token-level reading of saved free generations (chosen log-prob, log p(</think>), entropy per token), 634 items, KV 3 bit: HX1017 / HG7 / DB7 with RSR, exact. (1) end-of-thinking hazard by position; (2) what the model believed at the letter-case slips of HG7. container, cwd D/E-0190"""
import json, glob, re, numpy as np
from concurrent.futures import ProcessPoolExecutor as X
from transformers import AutoTokenizer
F = {'HX1017': 'out/s2/RSR_0?.jsonl', 'HG7': 'out/s5/HG7_0?.jsonl', 'DB7': 'out/s3/DBR_0?.jsonl', 'EXACT': '../E-0187/out/ex/ex_0?.jsonl'}; TE = 248069; B = [0, 512, 1024, 2048, 4096, 8192, 16384]
def one(a):
    n, f = a; o = []
    for r in map(json.loads, open(f)):
        g = r['gen']; s = np.array(r['st'], np.float32)[:, :4]; off = len(g) - len(s); t = g.index(TE) if TE in g else len(g); q = s[:max(t - off, 1)]; h = []
        for x, y in zip(B, B[1:]): w = q[x:y]; h.append((len(w), float(np.exp(w[:, 1]).sum()), float(w[:, 3].sum()), float(-w[:, 0].sum()), float((w[:, 0] < np.log(.1)).sum())) if len(w) else (0,) * 5)
        o.append((n, r['group'], r['meta']['task'], h, t, off, g[t:] if n == 'HG7' else None, s[max(t - off, 0):].tolist() if n == 'HG7' else None, r['meta']['gold'] if n == 'HG7' else None))
    return o
if __name__ == '__main__':
    J = [(n, f) for n, p in F.items() for f in sorted(glob.glob(p))]; R = [x for l in X(8).map(one, J) for x in l]; out = {}
    for tk in ('math', 'zebra'):
        for n in F:
            H = np.array([x[3] for x in R if x[0] == n and x[2] == tk]); c = H[:, :, 0].sum(0); print(tk, n, len(H), 'tokens at risk', c.astype(int).tolist()); out[tk, n] = {k: (H[:, :, i].sum(0) / np.maximum(c, 1) * m).round(4).tolist() for k, i, m in (('expected closes per 1,000 tokens', 1, 1000), ('entropy', 2, 1), ('surprise of chosen', 3, 1), ('chosen p<0.1, %', 4, 100))}
            for k, v in out[tk, n].items(): print('     ', k, v)
    T = AutoTokenizer.from_pretrained('/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'); E = []; ref = []
    for x in R:
        if x[0] != 'HG7' or x[2] != 'zebra': continue
        g, s, K = x[6], x[7], x[8]['header'][1:]; P = [T.decode([t]) for t in g]; pos = np.cumsum([0] + [len(p) for p in P]); t = ''.join(P); j = t.find('"solution"')
        if j < 0: continue
        for m in re.finditer(r'"([^"\n]{2,40})"\s*:', t[j:]):
            k = m.group(1); w = [q for q in K if q.lower() == k.lower()]
            if not w: continue
            a = j + m.start(1)
            if k == w[0]: i = int(np.searchsorted(pos, a, 'right') - 1); (ref.append((s[i][0], s[i][3])) if i < len(s) else 0); continue
            d = next(u for u in range(len(k)) if k[u] != w[0][u]); i = int(np.searchsorted(pos, a + d, 'right') - 1)
            if i < len(s): E.append((x[1], w[0], k, round(float(np.exp(s[i][0])), 3), round(s[i][3], 3)))
    fst = {}; [fst.setdefault(e[0], e) for e in E]; p = np.array([e[3] for e in fst.values()]); q = np.exp(np.array(ref)[:, 0])
    print('letter-case slips: answers', len(fst), 'keys', len(E), '| p(chosen wrong token) at the FIRST slip: quartiles', np.percentile(p, (0, 25, 50, 75, 100)).round(3).tolist(), 'entropy median', np.median([e[4] for e in fst.values()])); print('right keys', len(ref), 'p quartiles', np.percentile(q, (1, 5, 25, 50)).round(4).tolist(), 'share p<0.9: %.4f' % (q < .9).mean()); [print('   ', e) for e in list(fst.values())[:12]]
    json.dump({'hazard': {f'{a}|{b}': v for (a, b), v in out.items()}, 'slips': E}, open('results/tok190.json', 'w'))
