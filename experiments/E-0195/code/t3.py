"""E-0572 step 3: length by task, KV3 against KV2, fresh questions. MATH / science scored here (boxed / letter); code only by length. usage: python -I t3.py OUTDIR TOKENIZER.json"""
import json, sys, glob, re, numpy as np
from tokenizers import Tokenizer
T = Tokenizer.from_file(sys.argv[2]); TE = T.token_to_id('</think>'); rng = np.random.default_rng(0); R = {2: {}, 3: {}, 16: {}}
sq = lambda s: re.sub(r'\\left|\\right|\\!|\\,|\\;|\\ |\s|\$|\\text\{([^}]*)\}', lambda m: m[1] or '', str(s)).replace('dfrac', 'frac').replace('tfrac', 'frac').strip('.')
def boxed(t):
    i = t.rfind('\\boxed{'); 
    if i < 0: return None
    d, j = 1, i + 7
    while j < len(t) and d: d += (t[j] == '{') - (t[j] == '}'); j += 1
    return t[i + 7:j - 1]
def right(m, t):
    if m['gold'] is None: return np.nan
    b = boxed(t)
    if m['task'] == 'sci':
        h = re.findall(r'(?i:answer)\s*(?:is)?[:\s*]*\(?\\?(?:boxed\{)?([A-J])\b', t); b = (re.findall(r'[A-J]', b or '') or h or [''])[-1]
    return float(sq(b) == sq(m['gold'])) if b else 0.
for k in (2, 3, 16):
    for f in glob.glob(f'{sys.argv[1]}/t3_*_k{k}.jsonl'):
        for r in map(json.loads, open(f)):
            g = r['gen']; e = g.index(TE) if TE in g else None; m = r['meta']; R[k][m['unit']] = dict(t=m['task'], n=len(g), think=e if e is not None else len(g), cap=float(not r['stopped']), ok=right(m, T.decode(g[e + 1:], skip_special_tokens=True)) if e is not None else (np.nan if m['gold'] is None else 0.))
for lo, hi in ((2, 3), (2, 16), (3, 16)):
    if not R[hi]: continue
    print(f'# KV {hi} -> {lo} bit (16 = the 8-bit control)')
    for t in ('math5', 'sci', 'lcb', None):
        I = sorted(u for u in R[hi] if u in R[lo] and t in (None, R[hi][u]['t']))
        if not I: continue
        a, b = ({k: np.array([R[w][u][k] for u in I]) for k in ('n', 'think', 'cap', 'ok')} for w in (lo, hi)); ix = rng.integers(0, len(I), (4000, len(I))); d = a['n'] - b['n']; p = 100 * (a['n'][ix].sum(1) / b['n'][ix].sum(1) - 1); q = lambda v: '[%+.1f, %+.1f]' % tuple(np.percentile(v, (2.5, 97.5)))
        print(f"## {t or 'all'} {len(I)}: tokens {b['n'].mean():.0f} -> {a['n'].mean():.0f}, {d.mean():+.0f} {q(d[ix].mean(1))}, {100*(a['n'].sum()/b['n'].sum()-1):+.1f} % {q(p)}; capped {100*b['cap'].mean():.1f} -> {100*a['cap'].mean():.1f}; longer in {100*np.mean(d>0):.0f} %")
        if t in ('math5', 'sci'):
            w = (a['ok'] > 0) & (b['ok'] > 0); z = d[w]; j = rng.integers(0, len(z), (4000, len(z))); print(f"   right {100*b['ok'].mean():.1f} -> {100*a['ok'].mean():.1f} ({q(100*(a['ok']-b['ok'])[ix].mean(1))}); right in both {w.sum()}: {z.mean():+.0f} {q(z[j].mean(1))}")
        w = (a['cap'] == 0) & (b['cap'] == 0); z = d[w]; j = rng.integers(0, len(z), (4000, len(z))); print(f'   neither capped {w.sum()}: {z.mean():+.0f} {q(z[j].mean(1))}')
