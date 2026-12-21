"""E-0185 spec builders v2 (after review v1; run in the container: tokenizer).
Prompts: batch c (results/prompts_c): main panel P = math[:160] + struct[:40] (Phase A, Exp 1 thinking window, Exp 2), calibration
C = math[160:180] + struct[40:48] (gates, Exp 0). Batch d (results/prompts_d, struct only, fresh): answer-window B2T reproduction.
Seeds: 185000 + item index pi (c: pi = 0..199 main, 1000+ calibration; d: pi = 2000 + i), common to every arm of an item.
J = {11, 12, 14} (E-0184 nomination), OUT = the other 21 GDN layers. Plans: HX1017 (default env) and B2T (spec field 'plan': br185 refuses a
spec whose plan differs from E168_PLAN).
usage:
  mkspecs185.py gates OUTDIR                        gpar (16 C rows, 512 tok), gparh (+ null hook arm G), g0 (mode-0 perturb vs dinit),
                                                    g0q (mode-1 quad rows: newest PW value perturbed directly vs the same change in D)
  mkspecs185.py exp2a OUTDIR                        Phase A 2x2 (QQ / JE / OE / EE) free full-cap rows from p0 on P
  mkspecs185.py e0gen OUTDIR [--n 16 --T 1536]      Exp 0 deployed free histories on C (graph)
  mkspecs185.py e0probe OUTDIR E0GEN_DIR SENS_DIR    Exp 0 probe rows forced along the e0gen histories (+ sensitivity files from sens185)
  mkspecs185.py x4 OUTDIR                           B2T format-deficit reproduction: x4h (HX: R0 + EE on batch d struct), x4b (B2T: R0 on
                                                    batch d struct + batch c struct[:40]; HX R0/EE of batch c struct come from Phase A QQ/EE)
  mkspecs185.py exp1 OUTDIR PHASEA_DIR X4_DIR       Exp 1: record passes (x1rec*), forced arm rows (x1*f), free to-cap arm rows (x1T, x1A)
  mkspecs185.py exp1s OUTDIR X4_DIR               Exp 1 struct stratum S of the T window (x4h HXR0 capped histories, t_b 1024)
  mkspecs185.py dev OUTDIR --per-job 88            headroom dev verdict: HXR0 vs EE (FP32 state) on E-0180 math200 + zebra150, full cap
  mkspecs185.py exp2b OUTDIR PHASEA_DIR EXP2A_JSON  Exp 2 Phase B (only if the Phase A all<J effect reproduces: EE - JE nostop CI > 0)
Exp 1 histories (frozen): T (thinking) = Phase A QQ rows (HX) with no </think> by the cap, item order, first 40, t_b = 1024.
A (answer) = x4b B2T R0 rows that emitted </think> at te and stopped; format-loss rows first (struct: no JSON object with all required keys
after the last </think>), then retained, item order, up to 32 in all; t_b = te + 1. A rows run under the B2T plan.
Forced arms (along the history; KL window W_h = min(256, len(hist) - t_b - 65) writes from t_b, W_h >= 32 else no forced rows; klref = EX):
R0 (also the record pass source), EX, F_W, X_1, X_W, Xw_W, V_1, V_W, O_W, R_W, {X, V, R}_g_W for G0..G4.
Free arms (to the 16,384 cap): R0, EX, F_end, V_end, O_end, R_end, V_256, R_256."""
import json, sys, os, hashlib, argparse, re
NL = 24; J = [11, 12, 14]; OUT = [j for j in range(NL) if j not in J]; ALL = list(range(NL))
GROUPS = {'G0': list(range(0, 5)), 'G1': list(range(5, 10)), 'G2': list(range(10, 15)), 'G3': list(range(15, 20)), 'G4': list(range(20, 24))}
SEED0 = 185000; TOKP = '/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'; OUTD = '/SSD/actquant_rloop/E-0185/out'
HOR = 64; E_ = 10 ** 9
L2S = lambda L: ','.join(map(str, L))


def items(pdir):
    m = json.load(open(f'{pdir}/math.json')); s = json.load(open(f'{pdir}/struct.json'))
    P = [dict(x, pi=i) for i, x in enumerate(m[:160] + s[:40])]
    C = [dict(x, pi=1000 + i) for i, x in enumerate(m[160:180] + s[40:48])]
    return P, C


def items_d(pdir_d):
    return [dict(x, pi=2000 + i) for i, x in enumerate(json.load(open(f'{pdir_d}/struct.json')))]


def ids_of(tok, x):
    return tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids


def row(rid, g, ids, seed, t_b=1, actions=(), sched=(), hist=(), after='free', n_end=16384, klref=None, arm=None, probe=0, meta=None, record=None):
    r = dict(rid=rid, group=g, prompt_ids=ids, hist=list(hist), kind='Q', t_b=t_b, actions=list(actions), sched=[list(z) for z in sched], after=after, seed=seed,
             n_end=n_end, klref=klref, meta=meta or {})
    if arm: r['arm'] = arm
    if probe: r['probe'] = 1
    if record is not None: r['record'] = int(record)
    return r


def pack(groups, per_job):
    jobs, cur = [], []
    for gr in groups:
        if cur and sum(map(len, cur)) + len(gr) > per_job: jobs.append(cur); cur = []
        cur.append(gr)
    if cur: jobs.append(cur)
    return jobs


def write_jobs(outdir, tag, groups, per_job, extra=None, extra_fn=None):
    """returns [(job name, rows)]; extra_fn(rows) -> per-job extra spec fields"""
    os.makedirs(outdir, exist_ok=True); man, res = [], []
    for i, job in enumerate(pack(groups, per_job)):
        rows = [r for gr in job for r in gr]; nm = f'{tag}_{i:02d}'; fn = f'{outdir}/{nm}.json'
        ex = dict(extra or {}); ex.update(extra_fn(rows) if extra_fn else {})
        json.dump(dict(rows=rows, seed=185 + i, **ex), open(fn, 'w'))
        man.append(dict(job=nm, rows=len(rows), groups=len(job), sha256=hashlib.sha256(open(fn, 'rb').read()).hexdigest())); res.append((nm, rows))
    json.dump(dict(tag=tag, jobs=man, extra=extra or {}), open(f'{outdir}/{tag}_manifest.json', 'w'), indent=1)
    print(tag, [(m['job'], m['rows']) for m in man]); return res


def read_rows(d, tag):
    out = {}
    for f in sorted(os.listdir(d)):
        if f.startswith(tag + '_') and f.endswith('.jsonl'):
            for l in open(f'{d}/{f}'): r = json.loads(l); out[r['rid']] = r
    return out


def read_phase(d, tag='x2a'):
    return {(r['meta']['hid'], r['meta']['arm']): r for r in read_rows(d, tag).values()}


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


# ------------------------------------------------------------------ gates
def gates(a, tok):
    _, C = items(a.pdir)
    gp = [[row(f"p{x['pi']}", f"p{x['pi']}", ids_of(tok, x), SEED0 + x['pi'], 1, n_end=512, meta=dict(item=x['id'], arm='R0'))] for x in C[:16]]
    write_jobs(a.outdir, 'gpar', gp, 64)
    gn = [[dict(r, arm=dict(kind='G', layers=ALL, t0=E_, nw=0)) for r in gr] for gr in gp]
    write_jobs(a.outdir, 'gparh', gn, 64)
    g0, g0q = [], []
    for x in C[:4]:
        ids = ids_of(tok, x); g = f"g{x['pi']}"; s = SEED0 + x['pi']; st1 = [1, [f'stopq@{L2S(ALL)}']]
        g0.append([row(f'{g}_PERT', g, ids, s, 1, sched=[st1, [64, [f'perturb:{s}:0.05@{L2S(ALL)}']]], n_end=96, meta=dict(arm='PERT')),
                   row(f'{g}_DIN', g, ids, s, 1, sched=[st1, [64, [f'dinit:{s}:0.05@{L2S(ALL)}']]], n_end=96, klref=f'{g}_PERT',
                       arm=dict(kind='G', layers=ALL, t0=E_, nw=0), meta=dict(arm='DIN')),
                   row(f'{g}_EX', g, ids, s, 1, sched=[st1], n_end=96, klref=f'{g}_PERT', meta=dict(arm='EX'))])
        # G0q: deployed quad rows (PW queue on). DIRECT: newest PW value += eps rms N(0,1) (re-packed fp8, the applied change p_7 dv^T);
        # DCH: the same applied change put into D (codec untouched); BASE: none. KL(DIRECT || DCH) vs KL(DIRECT || BASE), steps 64-71 / 64-95.
        gq = f"q{x['pi']}"
        g0q.append([row(f'{gq}_DIRECT', gq, ids, s, 1, sched=[[64, [f'qperturb:{s}:0.5@{L2S(ALL)}']]], n_end=96, meta=dict(arm='DIRECT')),
                    row(f'{gq}_DCH', gq, ids, s, 1, sched=[[64, [f'qdinit:{s}:0.5@{L2S(ALL)}']]], n_end=96, klref=f'{gq}_DIRECT',
                        arm=dict(kind='G', layers=ALL, t0=E_, nw=0), meta=dict(arm='DCH')),
                    row(f'{gq}_BASE', gq, ids, s, 1, n_end=96, klref=f'{gq}_DIRECT', meta=dict(arm='BASE'))])
    write_jobs(a.outdir, 'g0', g0, 64)
    write_jobs(a.outdir, 'g0q', g0q, 64)


# ------------------------------------------------------------------ Phase A
def exp2a(a, tok):
    P, _ = items(a.pdir); groups = []
    arms = [('QQ', []), ('JE', [f'stopq@{L2S(J)}']), ('OE', [f'stopq@{L2S(OUT)}']), ('EE', [f'stopq@{L2S(ALL)}'])]
    for x in P:
        ids = ids_of(tok, x); g = f"c{x['pi']:03d}"; meta = dict(hid=g, item=x['id'], task=x['kind'], pi=x['pi'])
        groups.append([row(f'{g}_{an}', g, ids, SEED0 + x['pi'], 1, acts, meta=dict(meta, arm=an)) for an, acts in arms])
    write_jobs(a.outdir, 'x2a', groups, 240)


# ------------------------------------------------------------------ Exp 0
def calib(a):
    _, C = items(a.pdir)
    return [x for x in C if x['kind'] == 'math'][:a.n - a.n // 4] + [x for x in C if x['kind'] == 'struct'][:a.n // 4]


def e0gen(a, tok):
    gr = [[row(f"e0_{x['pi']}", f"e0_{x['pi']}", ids_of(tok, x), SEED0 + x['pi'], 1, n_end=a.T, meta=dict(item=x['id'], task=x['kind'], arm='R0'))] for x in calib(a)]
    write_jobs(a.outdir, 'e0gen', gr, 64)


def e0probe(a, tok):
    H = read_rows(a.phase, 'e0gen'); gr = []; sens = {}
    for x in calib(a):
        r = H[f"e0_{x['pi']}"]; rid = f"e0p_{x['pi']}"
        gr.append([row(rid, rid, r['prompt_ids'], r['seed'], 1, hist=r['gen'], after='forced', n_end=len(r['gen']), probe=1,
                       meta=dict(item=x['id'], task=x['kind'], arm='R0probe', src=r['rid']))])
        sens[rid] = f"{a.sens}/sens_{r['rid']}.npz"
    write_jobs(a.outdir, 'e0probe', gr, 64, extra_fn=lambda rows: dict(sens={r['rid']: sens[r['rid']] for r in rows}, sens_n0=a.n0))


# ------------------------------------------------------------------ answer window: B2T reproduction
def x4(a, tok):
    P, _ = items(a.pdir); D = items_d(a.pdir_d); cs = [x for x in P if x['kind'] == 'struct']
    assert len(cs) == 40 and len(D) >= 100
    h = []
    for x in D:
        ids = ids_of(tok, x); g = f"d{x['pi']}"; meta = dict(hid=g, item=x['id'], task=x['kind'], pi=x['pi'], plan='HX1017')
        h.append([row(f'{g}_HXR0', g, ids, SEED0 + x['pi'], 1, meta=dict(meta, arm='HXR0')),
                  row(f'{g}_EE', g, ids, SEED0 + x['pi'], 1, [f'stopq@{L2S(ALL)}'], meta=dict(meta, arm='EE'))])
    write_jobs(a.outdir, 'x4h', h, 240, extra=dict(plan='HX1017'))
    b = []
    for x in D + cs:
        ids = ids_of(tok, x); g = f"d{x['pi']}" if x['pi'] >= 2000 else f"c{x['pi']:03d}"
        b.append([row(f'{g}_B2T', g, ids, SEED0 + x['pi'], 1, meta=dict(hid=g, item=x['id'], task=x['kind'], pi=x['pi'], plan='B2T', arm='B2TR0'))])
    write_jobs(a.outdir, 'x4b', b, 240, extra=dict(plan='B2T'))


# ------------------------------------------------------------------ Exp 1
def forced_arms(t_b, W, fut):
    """every removal arm on forced rows carries the history's future record (manipulation check: share of the future-read energy removed)
    and, except F, the COMMON attainable target (review v2): per write and head the energy every compared basis X, Xw, V, O, R can remove"""
    A = [('R0', None, []), ('EX', None, [f'stopq@{L2S(ALL)}']), ('F_W', dict(kind='F', layers=ALL, t0=t_b, nw=W, fut=fut), []),
         ('FLOOR', None, [f'qperturb:{t_b}:0.001@{L2S(ALL)}'])]      # engine rounding floor (g0qd): KL(R0 || FLOOR), klref = R0
    for k, nw in (('X', 1), ('X', W), ('Xw', W), ('V', 1), ('V', W), ('O', W), ('R', W)):
        A.append((f"{k}_{'1' if nw == 1 else 'W'}", dict(kind=k, layers=ALL, t0=t_b, nw=nw, fut=fut, common=True), []))
    for g, Lg in GROUPS.items():
        for k in ('X', 'V', 'R'):
            A.append((f'{k}_{g}_W', dict(kind=k, layers=Lg, t0=t_b, nw=W, fut=fut, common=True), []))
    # (B) in-codec fold arms (decision C): dE folded into the next write's pre-encode state and re-quantised; FBZ = the same path, dE = 0 (their control)
    A.append(('FBZ', dict(kind='Z', layers=ALL, t0=t_b, nw=W, fold=True), []))
    A.append(('FBF_W', dict(kind='F', layers=ALL, t0=t_b, nw=W, fut=fut, fold=True), []))
    for k in ('X', 'Xw', 'V', 'R'):
        A.append((f'FB{k}_W', dict(kind=k, layers=ALL, t0=t_b, nw=W, fut=fut, common=True, fold=True), []))
    return A


def free_arms(t_b):
    A = [('R0', None, []), ('EX', None, [f'stopq@{L2S(ALL)}']), ('F_end', dict(kind='F', layers=ALL, t0=t_b, nw=E_), [])]
    for k in 'VOR': A.append((f'{k}_end', dict(kind=k, layers=ALL, t0=t_b, nw=E_), []))
    for k in 'VR': A.append((f'{k}_256', dict(kind=k, layers=ALL, t0=t_b, nw=256), []))
    return A


def exp1(a, tok):
    assert tok.convert_tokens_to_ids('</think>') == TE_ID
    P, _ = items(a.pdir); D = items_d(a.pdir_d); X = {f"c{x['pi']:03d}": x for x in P}; X.update({f"d{x['pi']}": x for x in D})
    ph = read_phase(a.phase); b2 = read_phase(a.x4dir, 'x4b')
    T = []
    for hid in sorted(k for k in X if k.startswith('c')):
        r = ph.get((hid, 'QQ'))
        if r is not None and TE_ID not in r['gen'] and not r['stopped']: T.append((hid, r, 1024))
    T = T[:40]
    loss, kept = [], []
    for (hid, arm), r in sorted(b2.items()):
        if TE_ID not in r['gen'] or not r['stopped']: continue
        te = len(r['gen']) - 1 - r['gen'][::-1].index(TE_ID)
        (kept if fmt_ok(tok.decode(r['gen']), X[hid]) else loss).append((hid, r, te + 1))
    loss.sort(key=lambda z: X[z[0]]['pi']); kept.sort(key=lambda z: X[z[0]]['pi'])
    Aset = (loss + kept)[:32]
    sel = dict(T=[h for h, _, _ in T], A=[h for h, _, _ in Aset], A_loss=[h for h, _, _ in loss][:32], n_T_available=len(T), n_A_loss=len(loss), n_A_kept=len(kept))
    for win, S, plan in (('T', T, 'HX1017'), ('A', Aset, 'B2T')):
        build_window(a, win, S, plan, X, sel)
    json.dump(sel, open(f'{a.outdir}/x1_selection.json', 'w'), indent=1)


def exp1s(a, tok):
    """struct stratum of the T window (coordinator 12-21, A-window option iii): x4h HX1017 R0 (HXR0) batch-d struct histories with no </think>
    by the cap and no stop, item order, up to 40, t_b = 1024, same forced / free arms as T; scored by exit and format retained."""
    assert tok.convert_tokens_to_ids('</think>') == TE_ID
    D = items_d(a.pdir_d); X = {f"d{x['pi']}": x for x in D}; h4 = read_phase(a.x4dir, 'x4h')
    S = [(hid, r, 1024) for (hid, arm), r in sorted(h4.items(), key=lambda z: X[z[0][0]]['pi'])
         if arm == 'HXR0' and TE_ID not in r['gen'] and not r['stopped']]
    sel = dict(S=[h for h, _, _ in S][:40], n_S_available=len(S), A_loss=[])
    build_window(a, 'S', S[:40], 'HX1017', X, sel)
    json.dump(sel, open(f'{a.outdir}/x1S_selection.json', 'w'), indent=1)


def build_window(a, win, S, plan, X, sel):
    if True:
        recg, fog, frg, Wd = [], [], [], {}
        for hid, r, t_b in S:
            W = min(256, len(r['gen']) - t_b - HOR - 1)
            if W >= 32: Wd[hid] = W
        # record pass (forced R0 along the history, q/k/a/b from t_b) -> future reads for the X / Xw arms
        for hid, r, t_b in S:
            if hid not in Wd: continue
            x = X[hid]; meta = dict(hid=hid, item=x['id'], task=x['kind'], window=win, t_b=t_b, W=Wd[hid], plan=plan, arm='REC', row='record')
            recg.append([row(f'{hid}{win}r', f'{hid}{win}r', r['prompt_ids'], r['seed'], t_b, hist=r['gen'], after='forced', n_end=t_b + Wd[hid] + HOR + 1,
                             record=t_b - 64, meta=meta)])         # from t_b - 64: the causal V subspace of the forced arms uses the history's queries
        rj = write_jobs(a.outdir, f'x1rec{win}', recg, 64, extra=dict(plan=plan))
        fut = {rw['meta']['hid']: f'{OUTD}/{nm}.jsonl.rec_{rw["rid"]}.npz' for nm, rows in rj for rw in rows}
        for hid, r, t_b in S:
            x = X[hid]; ids = r['prompt_ids']; seed = r['seed']; hist = r['gen']
            meta = dict(hid=hid, item=x['id'], task=x['kind'], window=win, t_b=t_b, plan=plan, fmt_loss=hid in sel['A_loss'])
            if hid in Wd:
                W = Wd[hid]
                fog.append([row(f'{hid}{win}f_{an}', f'{hid}{win}f', ids, seed, t_b, acts, hist=hist, after='forced', n_end=t_b + W + 1,
                                klref=None if an == 'EX' else (f'{hid}{win}f_R0' if an == 'FLOOR' else f'{hid}{win}f_EX'), arm=arm, meta=dict(meta, arm=an, row='forced', W=W))
                            for an, arm, acts in forced_arms(t_b, W, fut[hid])])
            frg.append([row(f'{hid}{win}_{an}', f'{hid}{win}', ids, seed, t_b, acts, hist=hist[:t_b], n_end=16384, arm=arm, meta=dict(meta, arm=an, row='free'))
                        for an, arm, acts in free_arms(t_b)])
        write_jobs(a.outdir, f'x1{win}f', fog, a.per_job, extra=dict(plan=plan))
        write_jobs(a.outdir, f'x1{win}', frg, a.per_job, extra=dict(plan=plan))


# ------------------------------------------------------------------ Exp 2 Phase B
def exp2b(a, tok):
    A2 = json.load(open(a.x2a_json))['all']['EE_minus_JE']
    if not (A2['lo'] > 0):
        print('Phase B NOT BUILT: the all<J effect did not reproduce in Phase A (EE - JE nostop', A2, ')'); return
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
        x = X[hid]; ids = ee['prompt_ids']; s = ee['seed']; g = f'{hid}b'
        st_all = [1, [f'stopq@{L2S(ALL)}']]; st_J = [1, [f'stopq@{L2S(J)}']]; src = f'{g}_SRC'; pre = ee['gen'][:n]
        tE, tJ = ee['gen'][n], je['gen'][n]
        meta = dict(hid=hid, item=x['id'], task=x['kind'], n_div=n, disc=hid in [h for h, *_ in disc], je_stop=je['stopped'], ee_stop=ee['stopped'])
        G = [row(src, g, ids, s, n, sched=[st_J], hist=pre, after='forced', n_end=n + 1, meta=dict(meta, arm='SRC'))]
        for prec, st in (('EE', st_all), ('JE', st_J)):
            for tn, tk in (('EE', tE), ('JE', tJ)):
                G.append(row(f'{g}_{prec}tok{tn}', g, ids, s, n + 1, sched=[st], hist=pre + [tk], meta=dict(meta, arm=f'{prec}tok{tn}')))
        G.append(row(f'{g}_INJP', g, ids, s, n, sched=[st_all, [n, [f'inject:{src}:+1@{L2S(OUT)}']]], hist=pre, meta=dict(meta, arm='INJP')))
        G.append(row(f'{g}_INJM', g, ids, s, n, sched=[st_all, [n, [f'inject:{src}:-1@{L2S(OUT)}']]], hist=pre, meta=dict(meta, arm='INJM')))
        groups.append(G)
    write_jobs(a.outdir, 'x2b', groups, 240)
    json.dump(dict(disc=[h for h, *_ in disc], conc_used=[h for h, *_ in conc[:32]], n_conc=len(conc), skipped=skip), open(f'{a.outdir}/x2b_selection.json', 'w'), indent=1)


# ------------------------------------------------------------------ headroom dev verdict (review 1221-2145)
def dev(a, tok):
    """FP32-state (EE: stopq on every GDN layer from t=1 = mode-0 fp32 slab; == F32 plan bitwise, E-0184 parity gate) vs HX1017+quad (HXR0) on
    the E-0183 dev items (E-0180 poc math200 + zebra150), free to 16,384, both rows of an item in one job, row seed = 162001 + idx (run170's seed)."""
    M_ = json.load(open('/SSD/actquant_rloop/E-0180/poc/math200.json')); Z_ = json.load(open('/SSD/actquant_rloop/E-0180/poc/zebra150.json'))
    its = [(x, 'math') for x in M_] + [(x, 'zebra') for x in Z_]
    order = []; mi, zi = [x for x in its if x[1] == 'math'], [x for x in its if x[1] == 'zebra']
    while mi or zi:                                       # interleave so every job has both tasks
        for L_, k in ((mi, 4), (zi, 3)):
            order += L_[:k]; del L_[:k]
    gr = []
    for x, task in order:
        ids = ids_of(tok, x); g = f"v{task[0]}{int(x['idx'])}"; sd = 162001 + int(x['idx'])
        meta = dict(hid=g, item=x['id'], idx=int(x['idx']), task=task, gold=x['gold'], plan='HX1017')
        gr.append([row(f'{g}_HXR0', g, ids, sd, 1, meta=dict(meta, arm='HXR0')), row(f'{g}_EE', g, ids, sd, 1, [f'stopq@{L2S(ALL)}'], meta=dict(meta, arm='EE'))])
    write_jobs(a.outdir, 'dev', gr, a.per_job, extra=dict(plan='HX1017'))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('cmd'); p.add_argument('outdir'); p.add_argument('rest', nargs='*')
    p.add_argument('--pdir', default='/SSD/actquant_rloop/E-0185/prompts_c'); p.add_argument('--pdir_d', default='/SSD/actquant_rloop/E-0185/prompts_d')
    p.add_argument('--n', type=int, default=16); p.add_argument('--T', type=int, default=1536); p.add_argument('--n0', type=int, default=128)
    p.add_argument('--per-job', type=int, default=258)
    a = p.parse_args(); R = a.rest
    if a.cmd == 'e0probe': a.phase, a.sens = R
    if a.cmd == 'exp1': a.phase, a.x4dir = R
    if a.cmd == 'exp1s': a.x4dir, = R
    if a.cmd == 'exp2b': a.phase, a.x2a_json = R
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKP)
    dict(gates=gates, exp2a=exp2a, e0gen=e0gen, e0probe=e0probe, x4=x4, exp1=exp1, exp1s=exp1s, dev=dev, exp2b=exp2b)[a.cmd](a, tok)
