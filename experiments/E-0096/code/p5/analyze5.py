"""E-0096 p5 analysis: per-token dNLL vs the bf16 fp trace reference (p3 fp.pt) for HF batch-1 W4 awqclipstd runs with a state codec x KV (fp | KIVI-4).
Also dNLL vs the same-KV fp32-state run (state-only delta, paired per token). Token-weighted over the 4 traces, 95% bootstrap over 512-token blocks,
position bins 0-2K / 2-4K / 4-8K / 8K+, share dNLL > 1, per trace. usage: analyze5.py <p5 dir> <p3 dir> <out md>"""
import glob, json, sys, numpy as np, torch
D, D3, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
BITS = dict(fp='32 (fp32)', pace='6.44 (E-0054 Table 2 cell, cited)')
rng = np.random.default_rng(0)
BINS = [(0, 2000), (2000, 4000), (4000, 8000), (8000, 10 ** 9)]
fp = torch.load(f'{D3}/fp.pt', weights_only=False); tr = [t[0] for t in fp['traces']]


def load(pattern):
    fs = sorted(glob.glob(pattern))
    if not fs: return None
    ds = [torch.load(f, weights_only=False) for f in fs]; d = ds[0]
    for e in ds[1:]: d['res'].update(e['res'])
    return d if all(i in d['res'] for i in tr) else None


def boot(d, blk=512, n=2000):
    nb = int(np.ceil(len(d) / blk)); s = np.array([d[i * blk:(i + 1) * blk].sum() for i in range(nb)]); c = np.array([len(d[i * blk:(i + 1) * blk]) for i in range(nb)])
    b = s[rng.integers(0, nb, (n, nb))].sum(1) / c[rng.integers(0, nb, (n, nb))].sum(1) if False else None
    idx = rng.integers(0, nb, (n, nb)); b = s[idx].sum(1) / c[idx].sum(1); return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


V = {}
for st in ['fp', 'pace', 'gga', 'gpw', 'rtn8']:
    d = load(f'{D}/hf_one_{st}_fp__*.pt')
    if d: V[(st, 'fp')] = d
    d = load(f'{D}/hf_one_{st}_kv4__*.pt')
    if d: V[(st, 'kv4')] = d
d = load(f'{D3}/hf_one_fp__*.pt');   V[('fp', 'kv4')] = d if d else V.get(('fp', 'kv4'))     # p3: same rule (W4, Sess90 KIVI-4, fp32 state, batch 1)
d = load(f'{D3}/hf_one_pace__*.pt'); V[('pace', 'kv4')] = d if d else V.get(('pace', 'kv4'))
V = {k: v for k, v in V.items() if v is not None}
order = [(s, k) for k in ('fp', 'kv4') for s in ['fp', 'pace', 'gga', 'gpw', 'rtn8'] if (s, k) in V]


def bpv(st, d):
    if st in BITS: return BITS[st]
    b = d.get('bpv'); return f'{b:.2f} (computed: E-0067 bytes_formula / sq bits_per_value)' if b else 'n/a'


def dn(v, ref):
    return {i: np.array(V[v]['res'][i]['nll']) - (np.array(ref['res'][i]['nll']) if ref is not V.get(v) else 0) for i in tr}


L = ['# E-0096 p5: state codecs on the long fp traces (HF batch 1, W4 awqclipstd, teacher-forced; descriptive)', '',
     f'Traces (idx, prompt, generated): {fp["traces"]}. Reference = p3 `fp` (BF16 W, BF16 KV, fp32 state). KV `fp` = BF16 cache, `kv4` = KIVI-4 (Sess90 rule, p3 `hf_one_*`; kv4 rows for fp32 / PACE48 are the p3 runs, same code path).', '']
S = {}
for title, ref_of in (('A. dNLL vs the bf16 fp trace reference (nats / token)', lambda v: fp), ('B. state-only delta: dNLL vs the same-KV fp32-state run (paired per token)', lambda v: V.get(('fp', v[1])))):
    L += [f'## {title}', '', '| state codec | bits / element | KV | trace | dNLL [95% CI] | share dNLL > 1 | 0-2K | 2-4K | 4-8K | 8K+ |', '|---|---|---|---|---|---|---|---|---|---|']
    for v in order:
        ref = ref_of(v)
        if ref is None: continue
        alld = []
        for i in tr:
            dd = np.array(V[v]['res'][i]['nll']) - np.array(ref['res'][i]['nll']); alld.append(dd)
            bn = [dd[a:b].mean() if len(dd[a:b]) else float('nan') for a, b in BINS]; lo, hi = boot(dd)
            L.append(f'| {v[0]} | {bpv(v[0], V[v])} | {v[1]} | {i} | {dd.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] | {(dd > 1).mean():.4f} | ' + ' | '.join(f'{x:+.4f}' for x in bn) + ' |')
        a_ = np.concatenate(alld); lo, hi = boot(a_)
        bn = [float(np.concatenate([x[a:b] for x in alld]).mean()) for a, b in BINS]
        L.append(f'| **{v[0]}** | **{bpv(v[0], V[v])}** | **{v[1]}** | **all** | **{a_.mean():+.4f}** [{lo:+.4f}, {hi:+.4f}] | {(a_ > 1).mean():.4f} | ' + ' | '.join(f'**{x:+.4f}**' for x in bn) + ' |')
        S[f'{title[0]}:{v[0]}:{v[1]}'] = dict(dnll=float(a_.mean()), ci=(lo, hi), big=float((a_ > 1).mean()), bins=bn)
    L.append('')
open(OUT, 'w').write('\n'.join(L)); json.dump(S, open(OUT.replace('.md', '.json'), 'w'), indent=1); print('\n'.join(L[-40:]))
