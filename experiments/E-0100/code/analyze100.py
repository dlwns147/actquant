"""E-0100 pilot analysis (reads results/pilot, results/smoke/bytes.json; writes results/pilot_summary.md and refreshes the marked block of report.md). runs in the tf5 container (mathscore)."""
import json, os, glob, collections
import numpy as np
import mathscore as M
X = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = f'{X}/results/pilot'
rows = collections.defaultdict(dict)
r2 = {}
for f in glob.glob(f'{P}/[RKS]_t*.jsonl') + glob.glob(f'{P}/R2_t*.jsonl'):
    for l in open(f):
        r = json.loads(l); k = (r['t'], r['id'], r['sample'])
        if r['arm'] == 'R2': r2[k] = r
        else: rows[k][r['arm']] = r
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
def boot(x):
    """mean and trace-level bootstrap 95% CI (10k) of per-trace values."""
    x = np.asarray(x, float); m = x[np.random.default_rng(0).integers(0, len(x), (10000, len(x)))].mean(1)
    return f"{x.mean():+.3f} [{np.quantile(m, .025):+.3f}, {np.quantile(m, .975):+.3f}]"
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
    if all(k in r2 for k in full):
        nz = {i: np.mean([not agree(r2[(t, i, v['R']['sample'])], v['R']) for v in vs]) for i, vs in by.items()}
        L.append(f"- seed-noise floor R2 (R at another seed) disagreement with R {np.mean(list(nz.values())):.3f}; paired K - R2 {boot([tr[i]['K'] - nz[i] for i in tr])}, S - R2 {boot([tr[i]['S'] - nz[i] for i in tr])}")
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
# ---------------------------------------------------------------- greedy, run to completion (exec_2)
GD = os.environ.get('GDIR', f'{X}/results/greedy')
g = collections.defaultdict(dict)
for f in glob.glob(f'{GD}/[RKS]_t*.jsonl'):
    for l in open(f):
        r = json.loads(l); g[(r['t'], r['id'])][r['arm']] = r
def gsig(r, i):
    key = f"{GD}/{r['npz']}"
    if key not in npz: z = np.load(key); npz[key] = (z['marg'], z['ent'])
    m, e = npz[key]; return float(m[r['row'], i]), float(e[r['row'], i])
def first_div(a, r):
    return next((i for i, (p, q) in enumerate(zip(a['gen_ids'], r['gen_ids'])) if p != q), None)
def looping(r):
    x = r['gen_ids'][-600:]
    return not r['finished'] and any(x[p:] == x[:-p] for p in range(1, 301) if len(x) > p)
def gtype(r):
    return r['ftype'] + ('+loop' if looping(r) else '')
G = [f"\n## Greedy, run to completion (argmax; cap 32,768 total tokens; 1 continuation per trace; finished = <|im_end|> within the cap)"]
G.append("Rows per arm / t: " + (", ".join(f"{a} t{t}: {n}/{ELIG[t]}" for (a, t), n in sorted(collections.Counter((r['arm'], r['t']) for v in g.values() for r in v.values()).items())) or "none yet"))
for t in sorted({k[0] for k in g}):
    full = {k[1]: v for k, v in sorted(g.items()) if k[0] == t and len(v) == 3}
    if not full: G.append(f"\n**t = {t}**: no trace has all of R / K / S yet."); continue
    V = list(full.values()); n = len(V)
    G.append(f"\n**t = {t}** ({n} of {ELIG[t]} eligible traces with R, K and S)")
    G += ["| arm | correct | finished | think closed | mean new tokens | agrees with R | failure types |", "|---|---|---|---|---|---|---|"]
    for a in 'RKS':
        vs = [v[a] for v in V]
        ag = '-' if a == 'R' else '%.3f' % np.mean([agree(v[a], v['R']) for v in V])
        G.append(f"| {a} | {np.mean([x['correct'] for x in vs]):.3f} | {np.mean([x['finished'] for x in vs]):.3f} | {np.mean([x['think_closed'] for x in vs]):.3f} | {np.mean([x['n'] for x in vs]):.0f} | {ag} | {dict(collections.Counter(gtype(x) for x in vs))} |")
    for lab, fn in (('correct', lambda v, a: float(v[a]['correct'])), ('finished', lambda v, a: float(v[a]['finished'])), ('disagrees with R', lambda v, a: float(a != 'R' and not agree(v[a], v['R'])))):
        G.append(f"- paired {lab}: " + ", ".join(f"{x} - {y} {boot([fn(v, x) - fn(v, y) for v in V])}" for x, y in ((('K', 'R'), ('S', 'R'), ('S', 'K')) if lab != 'disagrees with R' else (('S', 'K'),))))
    for a in 'KS':
        fd = [(v, first_div(v[a], v['R'])) for v in V]; d = [(v, i) for v, i in fd if i is not None]; s_ = [i for _, i in d]
        G.append(f"- {a} first divergence from R: {len(d)}/{n} diverge" + (f"; step min {min(s_)}, q25 {np.quantile(s_, .25):.0f}, median {np.median(s_):.0f}, q75 {np.quantile(s_, .75):.0f}, max {max(s_)}; bins <32: {sum(i < 32 for i in s_)}, 32-255: {sum(32 <= i < 256 for i in s_)}, 256-1023: {sum(256 <= i < 1024 for i in s_)}, >=1024: {sum(i >= 1024 for i in s_)}; at that step median top-2 margin R {np.median([gsig(v['R'], i)[0] for v, i in d]):.3f} / {a} {np.median([gsig(v[a], i)[0] for v, i in d]):.3f}, entropy R {np.median([gsig(v['R'], i)[1] for v, i in d]):.2f}" if d else ""))
        c = collections.Counter((v['R']['correct'], v[a]['correct']) for v in V)
        G.append(f"- {a} correctness flips vs R: R right -> {a} wrong {c[(True, False)]}, R wrong -> {a} right {c[(False, True)]}, both right {c[(True, True)]}, both wrong {c[(False, False)]}")
    for lab, key in (('level', lambda v: v['R']['level']), ('ref tokens left', lambda v: '<=4096' if v['R']['ref_left'] <= 4096 else ('4097-16384' if v['R']['ref_left'] <= 16384 else '>16384')), ('R finished', lambda v: v['R']['finished']), ('R correct', lambda v: v['R']['correct'])):
        gr = collections.defaultdict(list)
        for v in V: gr[key(v)].append(v)
        G.append(f"- by {lab} (correct R/K/S; agrees K/S; finished R/K/S): " + "; ".join(f"{k}: n {len(vs)}, " + "/".join(f"{np.mean([v[a]['correct'] for v in vs]):.2f}" for a in 'RKS') + "; " + "/".join(f"{np.mean([agree(v[a], v['R']) for v in vs]):.2f}" for a in 'KS') + "; " + "/".join(f"{np.mean([v[a]['finished'] for v in vs]):.2f}" for a in 'RKS') for k, vs in sorted(gr.items(), key=lambda x: str(x[0]))))
    for a in 'KS':
        for lab, cond in (('loss', lambda v: v['R']['correct'] and not v[a]['correct']), ('win', lambda v: v[a]['correct'] and not v['R']['correct']), ('same outcome', lambda v: v['R']['correct'] and v[a]['correct'])):
            ex = next(((i, v) for i, v in full.items() if cond(v)), None)
            if ex is None: G.append(f"- example {a} {lab}: none"); continue
            i, v = ex; j = first_div(v[a], v['R'])
            G.append(f"- example {a} {lab}: {i}: R `{v['R']['answer']}` ({gtype(v['R'])}, {v['R']['n']} tok), {a} `{v[a]['answer']}` ({gtype(v[a])}, {v[a]['n']} tok), first divergence {j}" + (f", margin R {gsig(v['R'], j)[0]:.3f} / {a} {gsig(v[a], j)[0]:.3f}" if j is not None else "") + f"; {a} tail: {json.dumps(v[a]['tail'][-120:])}")
gt = [json.loads(l) for f in glob.glob(f'{GD}/timing_*.jsonl') for l in open(f)]
if gt:
    G.append("\n**Greedy cost** (decode + prefill of finished slices)")
    for k in sorted({(x['arm'], x['t']) for x in gt}):
        v = [x for x in gt if (x['arm'], x['t']) == k]
        G.append(f"- {k[0]} t={k[1]}: {sum(x['decode_s'] + x['prefill_s'] for x in v) / 3600:.2f} GPU-h, {len(v)} slices, steps {[x['steps'] for x in v]}, {1e3 * sum(x['decode_s'] for x in v) / sum(x['steps'] for x in v):.0f} ms per 32-row step")
    G.append(f"- total {sum(x['decode_s'] + x['prefill_s'] for x in gt) / 3600:.2f} GPU-h")

tim = [json.loads(l) for f in glob.glob(f'{P}/timing_*.jsonl') for l in open(f)]
if tim:
    L.append("\n**Cost** (RTXPro6000, one 32-row slice at a time)")
    for k in sorted({(x['arm'], x['t']) for x in tim}):
        v = [x for x in tim if (x['arm'], x['t']) == k]; sec = np.mean([x['decode_s'] + x['prefill_s'] for x in v]); st = np.mean([x['steps'] for x in v])
        L.append(f"- {k[0]} t={k[1]}: {sec / 32:.1f} GPU-s per continuation ({1e3 * np.mean([x['decode_s'] / x['steps'] for x in v]):.0f} ms/step, mean steps {st:.0f}), held cache bytes per seq {v[0]['held_bytes_per_seq'] / 2 ** 20:.1f} MiB")
    per = {k: np.mean([(x['decode_s'] + x['prefill_s']) / 32 for x in tim if x['arm'] == k]) for k in {x['arm'] for x in tim} & set('RKS')}
    n_units = sum(ELIG.values())
    tot = n_units * 8 * sum(per.values()) / 3600
    L.append(f"- full design at eligible n ({n_units} trace x t units x 8 samples): R+K+S = {tot:.1f} GPU-h; the 5 registered arms (+S6, Sb, costed at S's rate) = {tot + n_units * 8 * 2 * per.get('S', 0) / 3600:.1f} GPU-h")
txt = "\n".join(G + ["\n## Sampled pilot (exec_1 + R2; 4,096 tokens)"] + L) + "\n"
if os.environ.get('GDIR'): print(txt); raise SystemExit(0)          # check run on stand-in files: report untouched
open(f'{X}/results/pilot_summary.md', 'w').write(txt)
rp = f'{X}/report.md'; s = open(rp).read(); a, b = '<!-- pilot:begin -->', '<!-- pilot:end -->'
if a in s:
    open(f'{rp}.{os.getpid()}', 'w').write(s[:s.index(a) + len(a)] + "\n" + txt + s[s.index(b):]); os.replace(f'{rp}.{os.getpid()}', rp)
print(txt)
