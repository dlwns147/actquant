"""E-0100 pilot analysis (reads results/pilot, results/smoke/bytes.json; writes results/pilot_summary.md and refreshes the marked block of report.md). runs in the tf5 container (mathscore)."""
import json, os, glob, collections
import numpy as np
import mathscore as M
X = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = f'{X}/results/pilot'
rows = collections.defaultdict(dict)
for f in glob.glob(f'{P}/[RKS]_t*.jsonl'):
    for l in open(f):
        r = json.loads(l); rows[(r['t'], r['id'], r['sample'])][r['arm']] = r
npz = {}
def sig(r, i):
    if r['npz'] not in npz: z = np.load(f"{P}/{r['npz']}"); npz[r['npz']] = (z['marg'], z['ent'])
    m, e = npz[r['npz']]; return float(m[r['row'], i]), float(e[r['row'], i])
def agree(a, r):
    if a['think_closed'] != r['think_closed']: return False
    if not r['think_closed']: return True
    if a['answer'] is None or r['answer'] is None: return a['answer'] == r['answer']
    return M.is_equiv(a['answer'], r['answer'])
ELIG = {2048: 45, 8192: 33, 16384: 23}; Z = 2.394
L = []; T = collections.Counter(len(v) for v in rows.values())
L.append(f"Continuations with all 3 arms: {T[3]} (planned 576); incomplete: {sum(n for k, n in T.items() if k < 3)}.")
for t in sorted({k[0] for k in rows}):
    full = {k: v for k, v in rows.items() if k[0] == t and len(v) == 3}
    if not full: continue
    by = collections.defaultdict(list)
    for (_, i, s), v in full.items(): by[i].append(v)
    tr = {i: {a: np.mean([not agree(v[a], v['R']) for v in vs]) for a in 'KS'} for i, vs in by.items()}
    d = np.array([x['S'] - x['K'] for x in tr.values()]); n = len(d); sd = d.std(ddof=1) if n > 1 else float('nan')
    L.append(f"\n**t = {t}** ({n} traces, {len(full)} continuations per arm)")
    L.append(f"- disagreement with R: K {np.mean([x['K'] for x in tr.values()]):.3f}, S {np.mean([x['S'] for x in tr.values()]):.3f}; d = S - K mean {d.mean():+.3f}, trace SD {sd:.3f}")
    L.append(f"- implied 95% half-width at eligible n = {ELIG[t]}: {1.96 * sd / ELIG[t] ** .5:.3f} unadjusted, {Z * sd / ELIG[t] ** .5:.3f} at Holm's first step (alpha/3); SD x1.25 (80% upper bound at 12 traces): {Z * 1.25 * sd / ELIG[t] ** .5:.3f}")
    L.append("- per trace (level, ref tokens left, K, S): " + "; ".join(f"{i.split('|')[1]} (L{by[i][0]['R']['level'][-1]}, {by[i][0]['R']['ref_left']}, {x['K']:.2f}, {x['S']:.2f})" for i, x in tr.items()))
    for a in 'RKS':
        vs = [v[a] for v in full.values()]
        line = f"- {a}: think closed within cap {np.mean([v['think_closed'] for v in vs]):.3f}, correct {np.mean([v['correct'] for v in vs]):.3f}, mean tokens {np.mean([v['n'] for v in vs]):.0f}, types {dict(collections.Counter(v['ftype'] for v in vs))}"
        if a != 'R':
            fd, m_a, e_a, m_r = [], [], [], []
            for v in full.values():
                x, y = v[a]['gen_ids'], v['R']['gen_ids']; i = next((k for k, (p, q) in enumerate(zip(x, y)) if p != q), None)
                if i is None: continue
                fd.append(i); m_a.append(sig(v[a], i)[0]); e_a.append(sig(v[a], i)[1]); m_r.append(sig(v['R'], i)[0])
            line += f"; diverged {len(fd)}/{len(full)}, first-divergence step median {np.median(fd) if fd else -1:.0f} (q25 {np.quantile(fd, .25) if fd else -1:.0f}, q75 {np.quantile(fd, .75) if fd else -1:.0f}), top-2 margin there median arm {np.median(m_a) if fd else -1:.2f} / R {np.median(m_r) if fd else -1:.2f}, entropy {np.median(e_a) if fd else -1:.2f}"
        L.append(line)
    for lab, key in (('level', lambda v: v['R']['level']), ('ref tokens left', lambda v: '<=4096' if v['R']['ref_left'] <= 4096 else '>4096'), ('R closed', lambda v: v['R']['think_closed'])):
        g = collections.defaultdict(list)
        for v in full.values(): g[key(v)].append(v)
        L.append(f"- by {lab}: " + "; ".join(f"{k}: n {len(vs)}, K {np.mean([not agree(v['K'], v['R']) for v in vs]):.3f}, S {np.mean([not agree(v['S'], v['R']) for v in vs]):.3f}" for k, vs in sorted(g.items(), key=lambda x: str(x[0]))))
    for a in 'KS':
        for want in (True, False):
            ex = next((v for k, v in sorted(full.items()) if v['R']['think_closed'] and agree(v[a], v['R']) == want), None)
            if ex is None: continue
            x, y = ex[a]['gen_ids'], ex['R']['gen_ids']; i = next((k for k, (p, q) in enumerate(zip(x, y)) if p != q), None)
            L.append(f"- example {a} {'agrees' if want else 'disagrees'}: {ex[a]['id']} sample {ex[a]['sample']}: R answer `{ex['R']['answer']}` ({ex['R']['ftype']}, {ex['R']['n']} tok), {a} `{ex[a]['answer']}` ({ex[a]['ftype']}, {ex[a]['n']} tok), first divergence {i}" + (f", margin {sig(ex[a], i)[0]:.2f}" if i is not None else ''))
tim = [json.loads(l) for f in glob.glob(f'{P}/timing_*.jsonl') for l in open(f)]
if tim:
    L.append("\n**Cost** (RTXPro6000, one 32-row slice at a time)")
    for k in sorted({(x['arm'], x['t']) for x in tim}):
        v = [x for x in tim if (x['arm'], x['t']) == k]; sec = np.mean([x['decode_s'] + x['prefill_s'] for x in v]); st = np.mean([x['steps'] for x in v])
        L.append(f"- {k[0]} t={k[1]}: {sec / 32:.1f} GPU-s per continuation ({1e3 * np.mean([x['decode_s'] / x['steps'] for x in v]):.0f} ms/step, mean steps {st:.0f}), held cache bytes per seq {v[0]['held_bytes_per_seq'] / 2 ** 20:.1f} MiB")
    per = {k: np.mean([(x['decode_s'] + x['prefill_s']) / 32 for x in tim if x['arm'] == k]) for k in {x['arm'] for x in tim}}
    n_units = sum(ELIG.values())
    tot = n_units * 8 * sum(per.values()) / 3600
    L.append(f"- full design at eligible n ({n_units} trace x t units x 8 samples): R+K+S = {tot:.1f} GPU-h; the 5 registered arms (+S6, Sb, costed at S's rate) = {tot + n_units * 8 * 2 * per.get('S', 0) / 3600:.1f} GPU-h")
txt = "\n".join(L) + "\n"
open(f'{X}/results/pilot_summary.md', 'w').write(txt)
rp = f'{X}/report.md'; s = open(rp).read(); a, b = '<!-- pilot:begin -->', '<!-- pilot:end -->'
if a in s: open(rp, 'w').write(s[:s.index(a) + len(a)] + "\n" + txt + s[s.index(b):])
print(txt)
