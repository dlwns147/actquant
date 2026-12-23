"""tok190b.py: how the thinking ends (saved free generations, 634 items; HX1017 / HG7 / DB7 with RSR, exact). p(</think>) at the real close, near misses, re-check words, and MATH tokens before / after the first statement of the right answer. Post hoc. container, cwd D/E-0190"""
import json, glob, re, numpy as np
from concurrent.futures import ProcessPoolExecutor as X
from transformers import AutoTokenizer
from tok190 import F, TE
T = AutoTokenizer.from_pretrained('/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'); W = re.compile(r"\b(wait|double[- ]check|re-?check|let me (?:re|verify|check)|alternatively|hold on)\b", re.I); nz = lambda s: re.sub(r'\\left|\\right|\\!|\\,|\s|dfrac|tfrac', lambda m: '' if 'frac' not in m.group() else 'frac', s)
def one(a):
    n, f = a; o = []
    for r in map(json.loads, open(f)):
        g = r['gen']; s = np.array(r['st'], np.float32); off = len(g) - len(s); c = TE in g; t = g.index(TE) if c else len(g); p = np.exp(s[:, 1]); q = p[:max(t - off, 0)]; txt = T.decode(g[:t]); fa = None
        if r['meta']['task'] == 'math':
            z = nz(str(r['meta']['gold'])); m = re.search(r'(?:answer(?:is|:|\*\*:?)*|boxed\{|=)\$*\\?(?:boxed\{)?' + re.escape(z) + r'(?![0-9.])', nz(txt)); fa = m.start() / max(len(nz(txt)), 1) * t if m else None
        o.append((n, r['meta']['task'], c, t, float(p[t - off]) if c and 0 <= t - off < len(p) else None, int((q > .1).sum()), len(W.findall(txt)), fa))
    return o
if __name__ == '__main__':
    R = [x for l in X(8).map(one, [(n, f) for n, p in F.items() for f in sorted(glob.glob(p))]) for x in l]
    for k in ('math', 'zebra'):
        for n in F:
            r = [x for x in R if x[:2] == (n, k)]; tk = sum(x[3] for x in r); pc = [x[4] for x in r if x[4] is not None]; l = f'{k:5s} {n:7s} closed {np.mean([x[2] for x in r]):.3f} | real closes per 1,000 tokens {1e3 * sum(x[2] for x in r) / tk:.3f} | p at the close median {np.median(pc):.3f}, share >0.9 {np.mean(np.array(pc) > .9):.2f} | near misses (p>0.1, not taken) per answer {np.mean([x[5] for x in r]):.2f} | re-check words per 1,000 {1e3 * sum(x[6] for x in r) / tk:.2f}'
            if k == 'math': h = [x for x in r if x[7] is not None]; l += f' | right answer stated {len(h)}/{len(r)}: median tokens before {np.median([x[7] for x in h]):.0f}, after {np.median([x[3] - x[7] for x in h]):.0f}, mean before {np.mean([x[7] for x in h]):.0f}, after {np.mean([x[3] - x[7] for x in h]):.0f}'
            print(l)
