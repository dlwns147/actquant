# 11-30 FORMAT-FAILURE TEST (registered PROJECT.md 11-30 21:2x; verdict data as judge / diagnosis). Per benchmarked config: rate of format failures
# over the verdict tasks; arm-vs-s0le differences vs early-layer (0-4) attention-W bits and vs the verdict macro.
import os, sys, json, re, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
PH = re.compile(r'\[(answer|ANSWER|Answer|your answer|label|LABEL)\]|<answer>|^\s*answer:\s*$', re.I)
YN = {'yes', 'no', 'yes.', 'no.'}
def fails(D, i, FAM):
    n = f = 0; kinds = {'placeholder': 0, 'empty': 0, 'yn_mismatch': 0, 'icl_invalid': 0}
    for t in [t for ts in FAM.values() for t in ts]:
        fp = f'{D}/m_helmet50_a100/helmet_{i}_len16384/{t[2:]}.jsonl' if t[0] == 'H' else f'{D}/m_lb16k_a100/longbench_{i}/pred/{t[2:]}.jsonl'
        if not os.path.exists(fp): return None
        for x in map(json.loads, open(fp)):
            if 'score' not in x: continue
            o = str(x.get('parsed_output') if t[0] == 'H' else x.get('pred', '')).strip(); n += 1; k = None
            if not o: k = 'empty'
            elif PH.search(o): k = 'placeholder'
            elif t == 'L:qasper':
                refs = [r.strip().lower() for r in (eval(x['answers']) if isinstance(x['answers'], str) else x['answers'])]
                if o.lower() in YN and not any(r in YN for r in refs): k = 'yn_mismatch'
            elif t.startswith('H:icl') and not re.fullmatch(r'-?\d+', o.split()[0] if o.split() else ''): k = 'icl_invalid'
            if k: kinds[k] += 1; f += 1
    return f / max(n, 1), kinds, n
for m in ('Qwen3-8B', 'Llama-3.1-8B-Instruct'):
    os.environ['M'] = m; vl = open('tests/analysis/verdict_len.py').read(); g = {}
    exec(vl[vl.index('import os'):vl.index('P = []')].replace("sys.modules.setdefault", "0 and sys.modules.setdefault"), g)
    sh, ATT = g['sh'], g['ATT']; early = lambda a: sum(sh[k][0] * sh[k][1] * np.mean(a['q']['w'][k][:5]) for k in ATT) / sum(sh[k][0] * sh[k][1] for k in ATT)
    vm = lambda I: np.mean([np.mean([np.mean([v[0] for v in I[t].values()]) for t in ts]) for ts in g['FAM'].values()])
    S0 = g['S0']; R = []
    for b in range(10):
        a0, _ = g['arch'](S0[0], b); I0 = g['items'](S0[0], b); f0 = fails(S0[0], b, g['FAM'])
        if I0 is None or f0 is None: continue
        if b in (0, 3, 4, 6) or not m.startswith('Q'): print(f'  {m[:5]} b{b} s0le format-failure rate {f0[0]:.4f} {f0[1]}')
        for nm, (Dd, fi) in g['A'].items():
            if not os.path.exists(Dd + '/archs.csv'): continue
            a, r = g['arch'](Dd, fi(b))
            if a is None or g['key'](a) == g['key'](a0) or r.get('same_as_s0le') == 'True': continue
            I = g['items'](Dd, fi(b)); f1 = fails(Dd, fi(b), g['FAM'])
            if I is None or f1 is None: continue
            R.append((b, nm, f1[0] - f0[0], early(a) - early(a0), vm(I) - vm(I0), f1[1]))
            if nm == 'knapsack': print(f'    b{b} knapsack: format-failure rate {f1[0]:.4f} (s0le {f0[0]:.4f}) {f1[1]} | verdict knapsack - s0le {R[-1][4]:+.2f} | early attnW {R[-1][3]:+.2f}')
    d = np.array([x[2] for x in R]); e = np.array([x[3] for x in R]); v = np.array([x[4] for x in R])
    print(f'== {m}: {len(R)} arm configs; corr(d format-fail, d early attnW) {np.corrcoef(d, e)[0, 1]:+.2f}; corr(d format-fail, d verdict) {np.corrcoef(d, v)[0, 1]:+.2f}; mean |d format-fail| {np.abs(d).mean():.4f}')
