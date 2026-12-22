"""E-0190 restore probe = br190.py (imported, not edited) + one row action, fired once at token t (sched = [[1, ['rsr']], [t, ['restore:ARM:EXRID:NONERID']]]).
It runs as every br185 action does: eager, between two graph replays, before the step that reads token t - 1. That step is st[t - 1] = the first token after the restore.
All writes are in place on the slice's own tensors (the captured graph reads views of them), so graph mode stays on.
What a row carries from step to step (scan() refuses the run if the engine holds another per-row tensor):
  state  codes, aux, qp / qps / qv / qvs (queue of the last 8 writes, not yet in the codes), f32 (used by mode 0 rows only), mode; d170.TT = encode count (equal in all rows of a text, asserted)
  conv   conv_states of the 24 gated-delta layers: the last inputs of the short causal convolution, bf16, not quantised                                              -> goes with ST
  kv     ak / av (packed 3-bit groups), wk / wv (bf16 ring of the tokens not packed yet, head pointer = lens % W, first unpacked token = done) of the 8 attention layers -> KV
  host   lens (= position id), done, rows (KV stage), next token: equal in all rows of a text by construction, asserted; rows / done / meta still copied with KV
ARM  ST    f32 slab := EX's exact state; conv := EX's; then the state is written ONCE with the deployed codec (reference fit, quad phase TT - 1 = the phase the next step decodes with,
           then the RSR pass of gdn190r, as for every write of the row); queue emptied, as at prompt end. So the first read after the restore sees one fresh rounding of the exact state.
     KV    kv := EX's, byte for byte.   BOTH  the two.   COPY (smoke)  BOTH, but the state stays exact fp32 (mode 0): its KL to EX must be 0.0 on every later token = nothing was forgotten.
Checks (assert): before the restore every row == NONE in all state / conv / kv bytes (also at tokens 2, 64, 512, to fail early); after it the bytes of each part == EX or == NONE as the arm says;
the fresh code decodes to the fit's own reconstruction; ST and BOTH hold the same codes; COPY's KL is 0. BRR_SYNC=1: rows that differ from NONE before the restore are counted, set to NONE
and go on (use only if the batch size makes the GEMMs depend on the row position).
Out: OUT.kl.npz (KL per token of every row, unrounded KL of the first 16 tokens, state error before / after); the .jsonl is removed after it is read (BRR_KEEP=1 keeps it: ~0.3 MB per row).
usage: brr190.py --spec specs/r_PLAN.json --out out/r/r_PLAN.jsonl [--no-graph]     env: as br190.py; E93_MF = rows"""
import os, sys, json, copy
import br190 as BN
import torch, numpy as np
import ls126, d170

BR, B, S = BN.BR, BN.BR.B, BN.S
QN = ('qp', 'qps', 'qv', 'qvs'); SN = ('codes', 'aux') + QN; KN = ('ak', 'av', 'wk', 'wv'); ARMS = ('ST', 'KV', 'BOTH', 'COPY'); NX = 16
SYNC = os.environ.get('BRR_SYNC', '0') == '1'; EARLY = (2, 64, 512)
P = dict(groups=[], t=None, eng=None, exact=[], left=0, err={}, sync_bytes=0, checks=[], fresh={})
_scanned = set()


def is_restore(a): return a.startswith('restore:')


def raw(t): return t.contiguous().view(torch.uint8)


# ---------------------------------------------------------------- the per-row carries, as {name: row tensor (a view)}
def parts(sl, r):
    e = sl.e; st = {(j, n): d[n][r] for j, d in sl.state['S'].items() for n in SN}
    cv = {(i, k): x[r] for i in e.rec for k, x in sl.cache.layers[i].conv_states.items() if torch.is_tensor(x)}
    kv = {(i, n): getattr(sl.cache.layers[i], n)[r] for i in e.att for n in KN}
    assert len(cv) >= len(e.rec) and st and kv, 'a carry is missing'
    return dict(state=st, conv=cv, kv=kv)


def scan(sl):
    """refuse unknown per-row tensors"""
    if id(sl) in _scanned: return
    MF = BR.EF.MF; bad = []; per = lambda x: torch.is_tensor(x) and x.dim() and x.shape[0] == MF
    for d in sl.state['S'].values(): bad += [('state', n) for n, x in d.items() if per(x) and n not in SN + ('f32', 'mode')]
    if sl.state.get('Q'): bad.append(('state', 'Q'))
    for i in sl.e.att: bad += [('att', i, n) for n, x in vars(sl.cache.layers[i]).items() if per(x) and n not in KN + ('lens',)]
    for i in sl.e.rec:
        L = sl.cache.layers[i]; bad += [('rec', i, n) for n, x in vars(L).items() if per(x)]
        bad += [('rec', i, n, k) for n, x in vars(L).items() if isinstance(x, dict) and n != 'conv_states' for k, y in x.items() if per(y)]      # recurrent_states holds None between steps
    assert not bad, ('per-row tensors this probe does not know', bad[:8]); _scanned.add(id(sl))


def ndiff(a, b): return sum(int((raw(a[k]) != raw(b[k])).sum()) for k in a)


def differ(sl, r, q, which=('state', 'conv', 'kv')):
    a, b = parts(sl, r), parts(sl, q); return {w: n for w in which if (n := ndiff(a[w], b[w]))}


def host(sl, r):
    it = sl.items[r]; return (int(sl.lens[r]), int(sl.done.get(r, 0)), int(d170.TT[r]), it['next'], len(it['_gen']), repr(sl.rows[r]))


def copy_part(sl, r, q, which):
    a, b = parts(sl, r), parts(sl, q)
    for w in which:
        for k, x in a[w].items(): x.copy_(b[w][k])


def check_before(sl, tag):
    """ST / KV / BOTH / COPY rows == the NONE row of their text (called before a step)"""
    for r, none, ex, arm in P['groups']:
        assert host(sl, r) == host(sl, none) == host(sl, ex), ('host carries differ', tag, r, host(sl, r), host(sl, none), host(sl, ex))
        assert all(int(d['mode'][r]) == int(d['mode'][none]) for d in sl.state['S'].values()), ('mode', tag, r)
        d = differ(sl, r, none)
        if d and SYNC: P['sync_bytes'] += sum(d.values())
        else: assert not d, ('row differs from NONE before the restore', tag, 'row', r, arm, 'bytes', d, 'BRR_SYNC=1 goes on')
    P['checks'].append(tag)


# ---------------------------------------------------------------- one deployed write of the f32 slab
def write_fresh(ss, stA, rows):
    """rows' f32 slab (exact state) -> codes / aux as one normal write of the row; queue emptied; mode kept."""
    import statecodecs as C
    MF = BR.EF.MF; T = {r: int(d170.TT[r]) - 1 for r in rows}; tt = d170.TT.clone() - 1; keep = dict(d170.CUR); n = 0
    try:
        for j, d in stA.items():
            md = torch.ones_like(d['mode'])
            for r in rows:
                md[r] = d['mode'][r]; assert int(md[r]) >= 1
                for q in QN: d[q][r].zero_()
                d170.CUR.update(layer=j, t=T[r]); ls126._write(ss, {'S': {j: d}}, [torch.tensor([r], dtype=torch.long, device=ss.dev)])      # batch-1 codec call, as join
                x = d['f32'][r:r + 1]; bits, w = ls126._plan(ss, j); ref = C.fit_codes(x, bits, w, ss.base.group, None)[0][0].float(); got = B.eff_state(ss, d, j, [r])[0]
                m = float((got - ref).abs().max() / ref.abs().max().clamp_min(1e-30)); assert m < 1e-5, ('stored code does not decode to the fit (phase / packing)', j, r, m)
                P['fresh'][j, r] = float((ref - x[0]).double().square().sum())
            cnt = torch.zeros(MF, ss.lay[j].H, 3, device=ss.dev)
            BN.G9.step(ss.lay[j], d, d['f32'], md, tt, S.ut[j], cnt, BN.LAM, j, d170.DM)
            for r in rows:
                if int(md[r]) < 2: continue
                e0, e1 = float(cnt[r, :, 1].double().sum()), P['fresh'][j, r]; assert abs(e0 - e1) <= 1e-2 * e1, ('RSR pass read another rounding than the write made', j, r, e0, e1); n += 1
    finally: d170.CUR.clear(); d170.CUR.update(keep)
    return n


def rel_err(ss, stA, r, ex):
    """|effective state(r) - EX's exact state|^2 / |EX|^2 per layer"""
    out = []
    for j, d in stA.items(): x = d['f32'][ex]; out.append(float((B.eff_state(ss, d, j, [r])[0] - x).double().square().sum() / x.double().square().sum()))
    return out


def restore(eng, sl, mine, rid2row):
    ss = eng.state_store; stA = sl.state['S']; J = [(r, *a[0].split(':')[1:]) for r, a in mine]
    assert sorted(r for r, *_ in J) == sorted(g[0] for g in P['groups']), 'all restores of a run fire at one token'
    check_before(sl, 'restore'); enc = []; t = len(sl.items[J[0][0]]['_gen'])
    for r, arm, ex, none in J:
        ex, none = rid2row[ex], rid2row[none]; assert all(int(d['mode'][ex]) == 0 for d in stA.values()), 'EX must be in the exact state'
        if none not in P['err']: P['err'][none] = rel_err(ss, stA, none, ex)
        if SYNC: copy_part(sl, r, none, ('state', 'conv', 'kv'))
        if arm in ('KV', 'BOTH', 'COPY'):
            copy_part(sl, r, ex, ('kv',)); sl.rows[r] = copy.deepcopy(sl.rows[ex]); sl.done[r] = sl.done.get(ex, 0); sl.lens[r] = sl.lens[ex]; sl.set_meta(r)
        if arm in ('ST', 'BOTH', 'COPY'):
            copy_part(sl, r, ex, ('conv',))
            for d in stA.values(): d['f32'][r].copy_(d['f32'][ex])
        if arm in ('ST', 'BOTH'): enc.append(r)
        if arm == 'COPY':
            if r in S.active: BN.retire(r, stA)
            for d in stA.values():
                for q in QN: d[q][r].zero_()
                d['mode'][r] = 0
    if enc: write_fresh(ss, stA, enc)
    first = {}
    for r, arm, exr, noner in J:                                        # after the copy: every part is EX's or NONE's, bytes
        ex, none = rid2row[exr], rid2row[noner]; k = arm in ('KV', 'BOTH', 'COPY'); s = arm in ('ST', 'BOTH', 'COPY')
        assert not differ(sl, r, ex if k else none, ('kv',)), ('kv', arm, r); assert not differ(sl, r, ex if s else none, ('conv',)), ('conv', arm, r)
        assert host(sl, r) == host(sl, ex)
        if not s: assert not differ(sl, r, none, ('state',)), ('state', arm, r)
        else:
            assert all(torch.equal(d['f32'][r], d['f32'][ex]) for d in stA.values()) and not any(bool(raw(d[q][r]).any()) for d in stA.values() for q in QN), ('state', arm, r)
        assert all(int(d['mode'][r]) == (0 if arm == 'COPY' else int(d['mode'][none])) for d in stA.values())
        if arm in ('ST', 'BOTH'):
            P['err'][r] = rel_err(ss, stA, r, ex); q = first.setdefault(exr, r); assert not differ(sl, r, q, ('state',)), ('ST and BOTH codes', r, q)
    P['t'] = t; P['left'] = NX; torch.cuda.synchronize(); m = lambda a: np.mean([np.mean(P['err'][r]) for r, x, *_ in J if x == a]) if any(x == a for _, x, *_ in J) else float('nan')
    print(f'[brr190] token {t}: {len(J)} rows restored, all byte checks passed; |S - S_EX|^2 / |S_EX|^2 (layer mean): NONE {np.mean([np.mean(P["err"][rid2row[n]]) for *_, n in J]):.3e}, ST {m("ST"):.3e}, BOTH {m("BOTH"):.3e}; bytes synced {P["sync_bytes"]}', flush=True)


# ---------------------------------------------------------------- hooks into br190 / br185
def install(rows):
    BN_install()
    prev = BR.apply185; b0 = BN.EI.build; idx = {x['rid']: r for r, x in enumerate(rows)}
    for r, x in enumerate(rows):
        for _, ac in x['sched']:
            for a in ac:
                if is_restore(a):
                    assert len(ac) == 1, ac; _, arm, ex, none = a.split(':'); e, n = rows[idx[ex]], rows[idx[none]]
                    assert arm in ARMS and all(x[k] == e[k] == n[k] for k in ('prompt_ids', 'hist', 'n_end')) and x['klref'] == n['klref'] == ex and x['sched'][:-1] == n['sched'], ('spec', x['rid'])
                    P['groups'].append((r, idx[none], idx[ex], arm))
    assert P['groups'], 'no restore row in the spec'

    def apply_r(eng, sl, todo, rid2row, hook):
        mine = [(r, a) for r, a in todo if any(map(is_restore, a))]; rest = [(r, a) for r, a in todo if not any(map(is_restore, a))]
        if rest: prev(eng, sl, rest, rid2row, hook)
        if mine: restore(eng, sl, mine, rid2row)
    BR.apply185 = apply_r; ref = [idx[x['klref']] if x.get('klref') else r for r, x in enumerate(rows)]

    def build(*a, **k):
        eng, ctx = b0(*a, **k); st0 = eng.step; P['eng'] = eng

        def step(sl, toks, m=None):
            scan(sl); n = max((len(it['_gen']) for it in sl.items if it), default=0)
            if P['t'] is None and n in EARLY: check_before(sl, n)
            lg = st0(sl, toks, m)
            if P['left']:
                L = torch.log_softmax(lg.float().reshape(BR.EF.MF, -1)[:len(rows)], -1); q = L[ref]; P['exact'].append((q.exp() * (q - L)).sum(-1).cpu().numpy()); P['left'] -= 1
            return lg
        eng.step = step; return eng, ctx
    BN.EI.build = build


BN_install = BN.install


def finish(rows, out):
    R = [json.loads(l) for l in open(out)]; assert [r['rid'] for r in R] == [x['rid'] for x in rows] and P['t'] is not None and len(P['exact']) == NX
    for r, x in zip(R, rows): assert r['gen'] == x['hist'][:x['n_end']] and len(r['st']) == x['n_end'] - 1 and r['stat_from'] == 0, r['rid']
    kl = np.array([[s[4] for s in r['st']] for r in R], np.float32); arm = np.array([x['meta']['arm'] for x in rows]); ex = np.stack(P['exact'], 1); t = P['t']
    assert np.abs(ex - kl[:, t - 1:t - 1 + NX]).max() < 1.1e-4, 'recorded KL and the unrounded KL disagree on the first token after the restore'
    nl = len(next(iter(P['err'].values()))); err = np.full((len(rows), nl), np.nan)
    for r, v in P['err'].items(): err[r] = v
    np.savez_compressed(out + '.kl.npz', kl=kl, first=ex, arm=arm, text=np.array([x['meta']['text'] for x in rows]), rid=np.array([x['rid'] for x in rows]), t=t, state_err=err, sync_bytes=P['sync_bytes'], checks=np.array([str(c) for c in P['checks']]),
                        mf=BR.EF.MF, plan=os.environ['E168_PLAN'])
    pre = {a: float(np.abs(kl[[g[0] for g in P['groups'] if g[3] == a], :t - 1] - kl[[g[1] for g in P['groups'] if g[3] == a], :t - 1]).max()) for a in ARMS if any(g[3] == a for g in P['groups'])}
    print('[brr190] KL of the first token after the restore (unrounded):', {str(a): float(ex[arm == a, 0].mean().round(7)) for a in dict.fromkeys(arm)}, 'max |KL - NONE| before it:', pre, flush=True)
    assert SYNC or not any(pre.values()), ('KL before the restore differs from NONE', pre)
    if (arm == 'COPY').any(): c = kl[arm == 'COPY'][:, t - 1:]; assert float(np.abs(ex[arm == 'COPY']).max()) == 0.0 and float(np.abs(c).max()) == 0.0, ('COPY is not EX: a carry was forgotten, or rows of a batch are not position-independent', float(np.abs(c).max())); print('[brr190] COPY row: KL 0.0 on all', c.shape[1], 'later tokens', flush=True)
    if os.environ.get('BRR_KEEP', '0') != '1': os.remove(out)
    print('[brr190] ALL CHECKS PASSED, checked before the restore at', P['checks'], flush=True)


def main():
    arg = lambda n: sys.argv[sys.argv.index(n) + 1]; rows = json.load(open(arg('--spec')))['rows']; out = arg('--out')
    BN.install = lambda: install(rows); BN.main(); finish(rows, out)


if __name__ == '__main__': main()
