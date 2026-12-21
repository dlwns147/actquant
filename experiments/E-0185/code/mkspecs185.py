"""E-0185 spec builders (run in the container: tokenizer). Panel = batch c (code/mkprompts185.py, results/prompts_c):
main panel P = math[:160] + struct[:40] (200 items, Exp 1 + Exp 2), calibration C = math[160:180] + struct[40:48] (28 items, Exp 0 only).
Seeds: 185000 + item index (common to every arm of an item).  J = {11, 12, 14} (E-0184 nomination), OUT = the other 21 GDN layers.
usage:
  mkspecs185.py exp2a OUTDIR                      Phase A 2x2 (QQ / JE / OE / EE) free full-cap rows from p0 (t_b = 1), MF 240 jobs
  mkspecs185.py gates OUTDIR                      gate jobs: parity (16 C rows, 512 tokens) and G0 superposition (mode-0 perturb vs channel)
  mkspecs185.py exp0 OUTDIR [--n 16 --T 1536]     probe rows (R0 free from p0) on C items
  mkspecs185.py exp1 OUTDIR PHASEA_DIR --rank R   Exp 1 forced + free rows from the Phase A QQ histories (selection rules below)
  mkspecs185.py exp2b OUTDIR PHASEA_DIR           Exp 2 Phase B (first-divergence swap / signed re-injection) rows
Exp 1 history selection (frozen): T (thinking) = QQ rows with no </think> by the cap, item order, first 40, t_b = 1024;
A (answer) = QQ rows that emitted </think> at te and stopped; format-loss rows first (struct: no JSON object with all required keys after the
last </think>; math: no \\boxed after the last </think>), then retained rows, item order, up to 32 in all; t_b = te + 1 (the window starts with
the write of the step that reads </think>).
Arms (per history, identical seed): R0; EX = stopq on all layers at t_b (positive control, exact state from t_b, past error kept);
F_all_256, F_all_end; {V, O, R}_all_{1, 256, end}; {V, O, R}_g_{1, 256} for the 5 layer groups G0 0-4, G1 5-9, G2 10-14, G3 15-19, G4 20-23.
Free rows: thinking n_end = t_b + 4096, answer n_end = t_b + 2048.  Forced rows (no *_end arms: inside the 256-step KL window they equal the
*_256 arms): along the QQ history, n_end = t_b + 320, klref = EX's forced row."""
import json, sys, os, hashlib, argparse, re
NL = 24; J = [11, 12, 14]; OUT = [j for j in range(NL) if j not in J]; ALL = list(range(NL))
GROUPS = {'G0': list(range(0, 5)), 'G1': list(range(5, 10)), 'G2': list(range(10, 15)), 'G3': list(range(15, 20)), 'G4': list(range(20, 24))}
SEED0 = 185000; TOKP = '/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'
L2S = lambda L: ','.join(map(str, L))


def items(pdir):
    m = json.load(open(f'{pdir}/math.json')); s = json.load(open(f'{pdir}/struct.json'))
    P = [dict(x, pi=i) for i, x in enumerate(m[:160] + s[:40])]
    C = [dict(x, pi=1000 + i) for i, x in enumerate(m[160:180] + s[40:48])]
    return P, C


def ids_of(tok, x):
    return tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids


def row(rid, g, ids, seed, t_b=1, actions=(), sched=(), hist=(), after='free', n_end=16384, klref=None, arm=None, probe=0, meta=None):
    r = dict(rid=rid, group=g, prompt_ids=ids, hist=list(hist), kind='Q', t_b=t_b, actions=list(actions), sched=[list(z) for z in sched], after=after, seed=seed,
             n_end=n_end, klref=klref, meta=meta or {})
    if arm: r['arm'] = arm
    if probe: r['probe'] = 1
    return r


def write_jobs(outdir, tag, groups, per_job, extra=None):
    os.makedirs(outdir, exist_ok=True); jobs, cur = [], []
    for gr in groups:
        if cur and sum(map(len, cur)) + len(gr) > per_job: jobs.append(cur); cur = []
        cur.append(gr)
    if cur: jobs.append(cur)
    man = []
    for i, job in enumerate(jobs):
        rows = [r for gr in job for r in gr]; fn = f'{outdir}/{tag}_{i:02d}.json'
        json.dump(dict(rows=rows, seed=185 + i, **(extra or {})), open(fn, 'w'))
        man.append(dict(job=f'{tag}_{i:02d}', rows=len(rows), groups=len(job), sha256=hashlib.sha256(open(fn, 'rb').read()).hexdigest()))
    json.dump(dict(tag=tag, jobs=man), open(f'{outdir}/{tag}_manifest.json', 'w'), indent=1)
    print(tag, [(m['job'], m['rows']) for m in man]); return man


def exp2a(a, tok):
    P, _ = items(a.pdir); groups = []
    arms = [('QQ', []), ('JE', [f'stopq@{L2S(J)}']), ('OE', [f'stopq@{L2S(OUT)}']), ('EE', [f'stopq@{L2S(ALL)}'])]
    for x in P:
        ids = ids_of(tok, x); g = f"c{x['pi']:03d}"; meta = dict(hid=g, item=x['id'], task=x['kind'], pi=x['pi'])
        groups.append([row(f'{g}_{an}', g, ids, SEED0 + x['pi'], 1, acts, meta=dict(meta, arm=an)) for an, acts in arms])
    write_jobs(a.outdir, 'x2a', groups, 240)


def gates(a, tok):
    _, C = items(a.pdir)
    # parity: 16 C rows R0 free 512 tokens; the same spec runs (i) graph, (ii) eager, (iii) eager with a null hook row set (arm G, no dinit: D = 0)
    gp = [[row(f"p{x['pi']}", f"p{x['pi']}", ids_of(tok, x), SEED0 + x['pi'], 1, n_end=512, meta=dict(item=x['id'], arm='R0'))] for x in C[:16]]
    write_jobs(a.outdir, 'gpar', gp, 64)
    gn = [[dict(r, arm=dict(kind='G', layers=ALL, t0=10 ** 9, nw=0, rank=8, wq=64)) for r in gr] for gr in gp]
    write_jobs(a.outdir, 'gparh', gn, 64)
    # G0: mode-0 rows (stopq all at t = 1); at t = 64: PERT += eps N(0,1) rms on all layers, DIN = the same tensor in the channel; EX untouched.
    # forced along a common history? none exists yet -> free rows with the same seed (identical until t = 64); KL(PERT || DIN) read on steps 64..95.
    g0 = []
    for x in C[:4]:
        ids = ids_of(tok, x); g = f"g{x['pi']}"; s = SEED0 + x['pi']; st1 = [1, [f'stopq@{L2S(ALL)}']]
        g0.append([row(f'{g}_PERT', g, ids, s, 1, sched=[st1, [64, [f'perturb:{s}:0.05@{L2S(ALL)}']]], n_end=96, meta=dict(arm='PERT')),
                   row(f'{g}_DIN', g, ids, s, 1, sched=[st1, [64, [f'dinit:{s}:0.05@{L2S(ALL)}']]], n_end=96, klref=f'{g}_PERT',
                       arm=dict(kind='G', layers=ALL, t0=10 ** 9, nw=0, rank=8, wq=64), meta=dict(arm='DIN')),
                   row(f'{g}_EX', g, ids, s, 1, sched=[st1], n_end=96, klref=f'{g}_PERT', meta=dict(arm='EX'))])
    write_jobs(a.outdir, 'g0', g0, 64)


def exp0(a, tok):
    _, C = items(a.pdir); C = [x for x in C if x['kind'] == 'math'][:a.n - a.n // 4] + [x for x in C if x['kind'] == 'struct'][:a.n // 4]
    gr = [[row(f"e0_{x['pi']}", f"e0_{x['pi']}", ids_of(tok, x), SEED0 + x['pi'], 1, n_end=a.T, probe=1, meta=dict(item=x['id'], task=x['kind'], arm='R0probe'))] for x in C]
    write_jobs(a.outdir, 'e0', gr, 64)


def read_phase(d, tag='x2a'):
    out = {}
    for f in sorted(os.listdir(d)):
        if f.startswith(tag) and f.endswith('.jsonl'):
            for l in open(f'{d}/{f}'): r = json.loads(l); out[(r['meta']['hid'], r['meta']['arm'])] = r
    return out


TE_ID = 248069     # </think> (Qwen3.5 tokenizer; verified against tok at build time)


def objs(txt):
    out = []; dec = json.JSONDecoder(); i = 0
    while True:
        j = txt.find('{', i)
        if j < 0: break
        try:
            o, e = dec.raw_decode(txt[j:]); i = j + e
            if isinstance(o, dict): out.append(o)
        except Exception: i = j + 1
    return out


def fmt_ok(text, x):
    """format retained (frozen): text after the last </think> holds a JSON object with all required keys (struct) / a \\boxed{ (math)"""
    if '</think>' not in text: return False
    ans = text.rsplit('</think>', 1)[1]
    if x['kind'] == 'struct': return any(all(k in o for k in x['required_keys']) for o in objs(ans))
    return '\\boxed' in ans


def arms_list(t_b, rank, wq=64):
    E = 10 ** 9; A = []
    A.append(('R0', None, [])); A.append(('EX', None, [f'stopq@{L2S(ALL)}']))
    A.append(('F_all_256', dict(kind='F', layers=ALL, t0=t_b, nw=256), [])); A.append(('F_all_end', dict(kind='F', layers=ALL, t0=t_b, nw=E), []))
    for k in 'VOR':
        for wn, nw in (('1', 1), ('256', 256), ('end', E)): A.append((f'{k}_all_{wn}', dict(kind=k, layers=ALL, t0=t_b, nw=nw), []))
    for g, Lg in GROUPS.items():
        for k in 'VOR':
            for wn, nw in (('1', 1), ('256', 256)): A.append((f'{k}_{g}_{wn}', dict(kind=k, layers=Lg, t0=t_b, nw=nw), []))
    return [(n, dict(c, rank=rank, wq=wq) if c else None, acts) for n, c, acts in A]


def exp1(a, tok):
    assert tok.convert_tokens_to_ids('</think>') == TE_ID
    P, _ = items(a.pdir); X = {f"c{x['pi']:03d}": x for x in P}; ph = read_phase(a.phase)
    T, Aset = [], []
    for hid in sorted(X):
        r = ph.get((hid, 'QQ'))
        if r is None: continue
        g = r['gen']
        if TE_ID not in g and not r['stopped']: T.append((hid, r, 1024))
    T = T[:40]
    loss, kept = [], []
    for hid in sorted(X):
        r = ph.get((hid, 'QQ'))
        if r is None or TE_ID not in r['gen'] or not r['stopped']: continue
        te = len(r['gen']) - 1 - r['gen'][::-1].index(TE_ID)
        (kept if fmt_ok(tok.decode(r['gen']), X[hid]) else loss).append((hid, r, te + 1))
    Aset = (loss + kept)[:32]
    sel = dict(T=[h for h, _, _ in T], A=[h for h, _, _ in Aset], A_loss=[h for h, _, _ in loss[:32]], n_T_available=None)
    for win, S, extra in (('T', T, 4096), ('A', Aset, 2048)):
        free, forced = [], []
        for hid, r, t_b in S:
            x = X[hid]; ids = r['prompt_ids'] if 'prompt_ids' in r else ids_of(tok, x); seed = r['seed']; hist = r['gen']
            meta = dict(hid=hid, item=x['id'], task=x['kind'], window=win, t_b=t_b, fmt_loss=hid in sel['A_loss'])
            fr, fo = [], []
            for an, arm, acts in arms_list(t_b, a.rank):
                fr.append(row(f'{hid}{win}_{an}', f'{hid}{win}', ids, seed, t_b, acts, hist=hist[:t_b], n_end=t_b + extra, arm=arm, meta=dict(meta, arm=an, row='free')))
                if an.endswith('_end'): continue        # forced KL window = the 256 writes from t_b: an *_end arm equals its *_256 arm there
                fo.append(row(f'{hid}{win}f_{an}', f'{hid}{win}f', ids, seed, t_b, acts, hist=hist, after='forced', n_end=min(len(hist), t_b + 320),
                              klref=None if an == 'EX' else f'{hid}{win}f_EX', arm=arm, meta=dict(meta, arm=an, row='forced')))
            free.append(fr); forced.append(fo)
        write_jobs(a.outdir, f'x1{win}', free, a.per_job)
        write_jobs(a.outdir, f'x1{win}f', forced, a.per_job)
    json.dump(sel, open(f'{a.outdir}/x1_selection.json', 'w'), indent=1)


def exp2b(a, tok):
    P, _ = items(a.pdir); X = {f"c{x['pi']:03d}": x for x in P}; ph = read_phase(a.phase)
    disc, conc, skip = [], [], []
    for hid in sorted(X):
        je, ee = ph.get((hid, 'JE')), ph.get((hid, 'EE'))
        if je is None or ee is None: continue
        gj, ge = je['gen'], ee['gen']; n = next((i for i in range(min(len(gj), len(ge))) if gj[i] != ge[i]), None)
        if n is None or n < 2: skip.append(hid); continue
        (disc if je['stopped'] != ee['stopped'] else conc).append((hid, n, je, ee))
    S = disc + conc[:32]; groups = []
    for hid, n, je, ee in S:
        x = X[hid]; ids = ee['prompt_ids'] if 'prompt_ids' in ee else ids_of(tok, x); s = ee['seed']; g = f'{hid}b'
        st_all = [1, [f'stopq@{L2S(ALL)}']]; st_J = [1, [f'stopq@{L2S(J)}']]; src = f'{g}_SRC'
        meta = dict(hid=hid, item=x['id'], task=x['kind'], n_div=n, disc=hid in [h for h, *_ in disc], je_stop=je['stopped'], ee_stop=ee['stopped'])
        groups.append([
            row(src, g, ids, s, n, sched=[st_J], hist=ee['gen'][:n], after='forced', n_end=n + 1, meta=dict(meta, arm='SRC')),
            row(f'{g}_BASE', g, ids, s, n, sched=[st_all], hist=ee['gen'][:n], meta=dict(meta, arm='BASE')),
            row(f'{g}_JEREP', g, ids, s, n, sched=[st_J], hist=ee['gen'][:n], meta=dict(meta, arm='JEREP')),
            row(f'{g}_SWAP', g, ids, s, n + 1, sched=[st_all], hist=ee['gen'][:n] + [je['gen'][n]], meta=dict(meta, arm='SWAP')),
            row(f'{g}_INJP', g, ids, s, n, sched=[st_all, [n, [f'inject:{src}:+1@{L2S(OUT)}']]], hist=ee['gen'][:n], meta=dict(meta, arm='INJP')),
            row(f'{g}_INJM', g, ids, s, n, sched=[st_all, [n, [f'inject:{src}:-1@{L2S(OUT)}']]], hist=ee['gen'][:n], meta=dict(meta, arm='INJM'))])
    write_jobs(a.outdir, 'x2b', groups, 240)
    json.dump(dict(disc=[h for h, *_ in disc], conc_used=[h for h, *_ in conc[:32]], n_conc=len(conc), skipped=skip), open(f'{a.outdir}/x2b_selection.json', 'w'), indent=1)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('cmd'); p.add_argument('outdir'); p.add_argument('phase', nargs='?')
    p.add_argument('--pdir', default='/SSD/actquant_rloop/E-0185/prompts_c'); p.add_argument('--rank', type=int, default=8)
    p.add_argument('--n', type=int, default=16); p.add_argument('--T', type=int, default=1536); p.add_argument('--per-job', type=int, default=258)
    a = p.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKP)
    dict(exp2a=exp2a, gates=gates, exp0=exp0, exp1=exp1, exp2b=exp2b)[a.cmd](a, tok)
