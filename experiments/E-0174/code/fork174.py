"""E-0174 p4/p5: fork-replay qualification at DECODE cadence (live EngineI step path, state re-encoded every token), K3 KV, reference codec, E-0169 128-token chunk prefill for the prompt.
usage: fork174.py <rollouts.jsonl from gen174.py> <out.json> [N_TIME=16]   env F174_NO (oracle tokens, 1536), F174_NTOK (timing tokens, 256)
Replay = eng.prefill(prompt) then the generated tokens fed one at a time through eng.step (forced decode); q_t = p(</think> | x_<t) from the step logits.
Fork at GDN layer j = decoder layers < L_j are stubbed with their recorded per-step outputs; layers >= L_j run with plan P[j, h -> b'].
Stages: moves (F); oracle (A twice-equal, B no-op fork, C changed-width fork vs independent, D 16-row batch vs single row = the generating configuration); timing; ceiling; projection. json saved after every stage."""
import os, sys, json, time, math, traceback
plan_path = os.environ['E168_PLAN']; os.environ['E126_SPLAN'] = plan_path
import arms126; arms126.pre('xx')
import engine98y as EY      # noqa: F401
import engine98k as EK      # noqa: F401
import engine98i as EI
import torch
A100 = arms126.add(); A100.ARMS['K3P'] = ('U3', None, 'S2_GGA_PW')
import chunk169 as CH
CH.CK['on'] = int(os.environ.get('E169_CHUNK', '128'))
import hyb93b as H, gen98 as G98, lib97
import arms as A

rollf, outf = sys.argv[1:3]; NT = int(sys.argv[3]) if len(sys.argv) > 3 else 16
R = {'status': 'running', 'stages': {}}
def save(): json.dump(R, open(outf, 'w'), indent=1, default=str)
def sync(): torch.cuda.synchronize()

model, tok, rt, wck = lib97.load(); att = H.Engine(model).att
lab, pk, st, _ = G98.resolve('K3P', 'unused')
eng, ctx = EI.build(model, tok, att, lab, pk, st, graph=False, check=False)
dev = eng.dev if hasattr(eng, 'dev') else 'cuda'
import contextlib
ES = contextlib.ExitStack(); ES.enter_context(torch.no_grad()); ES.enter_context(rt.context()); ES.enter_context(ctx())
core = next(m for m in model.modules() if hasattr(m, 'layers') and hasattr(m, 'norm') and len(m.layers) > 8)
layers = core.layers; NL = len(layers)
lm = model.get_output_embeddings()
rec = list(eng.rec); method = eng.state_store.method; base = eng.state_store.base       # EngineI keeps the codec on its state store (FastStore.method / .base)
TE = tok.convert_tokens_to_ids('</think>')
R['env'] = dict(gpu=torch.cuda.get_device_name(), NL=NL, n_gdn=len(rec), rec=rec, chunk=CH.CK['on'], plan=plan_path, plan_layers=sorted(base.plan.keys()), host=os.uname().nodename)
save()

# ---------------------------------------------------------------- replay (decode cadence)
# Forced decode through the live engine path: prompt = eng.prefill (prompt boundary), then the generated tokens go in ONE at a time through eng.step
# (eager: the state store disables graphs), so the state is re-encoded every token exactly as in generation. q_t = p(</think> | x_<t) from the step logits.
MFR = EI.EF.MF
OUTS = {}; STEP = [0]
def fdecode(rws, N, record=False, L=None, outs=None, keep_state=False):
    """rws: rows (prompt_ids, gen_ids); N generated tokens fed. -> dict(q [n, N] fp64 cpu: q[r, t] = p(TE | x_<t), dt, nstep, sha [n])
    L: skip decoder layers < L (single row) and return outs[i][step] instead; record: store every layer's output per step in OUTS."""
    n = len(rws); Tmax = ((max(len(r[0]) for r in rws) + N + 16 + 1023) // 1024) * 1024
    hs = []
    if record:
        OUTS.clear()
        for i, ly in enumerate(layers):
            OUTS[i] = []; hs.append(ly.register_forward_hook(lambda m, a, o, i=i: OUTS[i].append(o)))
    sl = eng.slice_cls(eng, Tmax); items = []; qs = [[] for _ in range(n)]; nxt = []
    def qof(lg): return (lg[:, TE] - torch.logsumexp(lg, -1)).exp().double()
    sync(); t0 = time.time()
    try:
        for r, (pid, gid) in enumerate(rws):
            c1, lg = eng.prefill(list(pid)); sl.join(r, c1, len(pid)); del c1
            it = dict(_gen=[gid[0]]); sl.items[r] = it; items.append(it); sl.set_meta(r); qs[r].append(qof(lg.view(1, -1))[0]); nxt.append(gid[0])
        if record:
            for i in OUTS: OUTS[i].clear()                                  # prefill outputs are not step outputs
        if L:                                                               # p5 fix: stub layers < L only AFTER the prompt prefill (p4 stubbed the prefill too:
            STEP[0] = 0                                                     # a recorded 1-token step output entered a P-token prefill -> rotary size mismatch)
            for i in range(L): layers[i].forward = (lambda *a, _i=i, **k: outs[_i][STEP[0]])
        for t in range(1, N):
            m = eng.tier_of(n); toks = torch.full((m,), eng.pad_id, dtype=torch.long)
            for r in range(n): toks[r] = rws[r][1][t - 1]
            if L: STEP[0] = t - 1
            lg = eng.step(sl, toks, m); q = qof(lg[:n])
            for r in range(n): qs[r].append(q[r])
    finally:
        for hk in hs: hk.remove()
        if L:
            for i in range(L): layers[i].__dict__.pop('forward', None)
    sync(); dt = time.time() - t0
    out = dict(q=torch.stack([torch.stack(x).cpu() for x in qs]), dt=dt, nstep=N - 1)
    del sl; torch.cuda.empty_cache()
    return out

def replay(row, N, **kw):
    """single-row forced decode of the first N generated tokens -> dict(q [N], dt)"""
    o = fdecode([(row['prompt_ids'], row['gen_ids'])], N, **kw); o['q'] = o['q'][0]; return o

def set_width(j, h, b):
    bits, w = base.plan[j]; bits = bits.clone(); old = int(bits[h]); bits[h] = b; base.plan[j] = (bits, w); base._pd.clear(); return old
def base_plan_snapshot(): return {k: (v[0].clone(), v[1]) for k, v in base.plan.items()}

# ---------------------------------------------------------------- data
rows = [json.loads(l) for l in open(rollf)]
boxed_ids = {i for t, i in tok.get_vocab().items() if 'boxed' in t}
def window(row):      # gen coordinates: q[t] = p(</think> | x_<t) for generated index t
    g = row['gen_ids']; te = [i for i, t in enumerate(g) if t == TE]; bx = [i for i, t in enumerate(g) if t in boxed_ids]
    end = te[0] + 1 if te else len(g)
    if te and bx and bx[0] < te[0]: return (bx[0] + 1, end), True
    if bx: return (bx[0] + 1, len(g)), True
    return (max(1, len(g) - 512), len(g)), False
for r in rows: r['win'], r['has_win'] = window(r)
R['rollouts'] = [dict(id=r['id'], P=len(r['prompt_ids']), n_gen=r['n_gen'], think_end=r['think_end'], hit_cap=r['hit_cap'], has_boxed_window=r['has_win'], win=r['win']) for r in rows]
save()
STAGES = os.environ.get('F174_STAGES', 'moves,oracle,timing,ceiling,projection').split(',')
def sta(name, fn):
    if name not in STAGES: return None
    t = time.time()
    try: R['stages'][name] = fn(); R['stages'][name]['ok'] = True
    except Exception as e: R['stages'][name] = dict(ok=False, err=repr(e), tb=traceback.format_exc()[-2500:])
    R['stages'][name]['wall'] = time.time() - t; save(); print('[fork174] stage', name, R['stages'][name].get('ok'), f'{R["stages"][name]["wall"]:.0f}s', R['stages'][name].get('err', ''), flush=True)
    return R['stages'][name]
eq = lambda a, b: bool(torch.equal(a['q'], b['q']))
mad = lambda a, b: float((a['q'] - b['q']).abs().max())
MENU = [2, 3, 4, 6, 8]
nb = lambda b: [m for m in MENU if m != b and abs(MENU.index(m) - MENU.index(b)) == 1] if b in MENU else []

def moves():
    out = dict(per_layer={}, by_width={}); tot = 0
    for j in sorted(base.plan):
        n = 0
        for b in base.plan[j][0].tolist():
            out['by_width'][str(b)] = out['by_width'].get(str(b), 0) + 1; n += len(nb(int(b)))
        out['per_layer'][str(j)] = n; tot += n
    out['moves_per_iteration'] = tot; out['heads'] = sum(len(base.plan[j][0]) for j in base.plan); return out
sta('moves', moves)

NO = int(os.environ.get('F174_NO', '1536'))
ro = [next(r for r in rows if r['has_win']), next(r for r in rows if not r['has_win'])] if any(r['has_win'] for r in rows) else rows[:2]
def oracle():
    o = dict(N=NO, rows=[r['id'] for r in ro])
    replay(ro[0], 64)                                                       # warm
    for k, r in enumerate(ro[:int(os.environ.get('F174_ORO', '2'))]):
        d = {}; N = min(NO, len(r['gen_ids']))
        a = replay(r, N, record=True); outs = {i: list(v) for i, v in OUTS.items()}; b = replay(r, N)
        d['A_decode_replay_twice_equal'] = eq(a, b); d['t_decode_s'] = [a['dt'], b['dt']]; d['q_mean'] = float(a['q'].mean()); d['q_max'] = float(a['q'].max())
        # D: the generating configuration = 16 rows in one slice (B=16 production batch), this row among them; q must equal the single-row decode
        others = [x for x in rows if x is not r][:15]; rb = fdecode([(x['prompt_ids'], x['gen_ids']) for x in [r] + others], N)
        dq = (rb['q'][0] - a['q']).abs(); d['D_batch16_vs_single_row'] = dict(max_abs_dq=float(dq.max()), equal=bool(torch.equal(rb['q'][0], a['q'])), max_rel=float((dq / a['q'].clamp_min(1e-30)).max()))
        d['B_noop_fork'] = {}
        for j in (0, 3, 11, 23):
            f = replay(r, N, L=rec[j], outs=outs); d['B_noop_fork'][str(j)] = dict(L=rec[j], equal=eq(a, f), max_abs_dq=mad(a, f), dt=f['dt'])
        d['C_changed_width_fork'] = {}
        for (j, h) in ((0, 0), (3, 5), (11, 17), (23, 31)):
            b0 = int(base.plan[j][0][h]); nbs = nb(b0)
            if not nbs: d['C_changed_width_fork'][f'{j}.{h}'] = dict(skipped=f'width {b0} has no menu neighbour'); continue
            for bn in nbs[:2]:
                old = set_width(j, h, bn)
                try: ind = replay(r, N); f = replay(r, N, L=rec[j], outs=outs)
                finally: set_width(j, h, old)
                d['C_changed_width_fork'][f'{j}.{h}:{b0}->{bn}'] = dict(fork_equals_independent=eq(ind, f), max_abs_dq=mad(ind, f), changed_vs_base_max_dq=mad(ind, a), changed_vs_base_sum_dq=float((ind['q'] - a['q']).sum()))
        o[f'row{k}'] = d; del outs; torch.cuda.empty_cache(); save()
    return o
sta('oracle', oracle)

NTOK = int(os.environ.get('F174_NTOK', '256'))
def timing():
    t = []
    for r in rows[:NT]:
        N = min(NTOK, len(r['gen_ids'])); pre = replay(r, 1)['dt']; a = replay(r, N, record=True); outs = {i: list(v) for i, v in OUTS.items()}
        d = dict(id=r['id'], P=len(r['prompt_ids']), N=N, t_prefill=pre, t_full=a['dt'], forks={})
        for j in (1, 6, 12, 18, 23):
            b0 = int(base.plan[j][0][3]); nbs = nb(b0); bn = nbs[0] if nbs else b0
            old = set_width(j, 3, bn)
            try: f = replay(r, N, L=rec[j], outs=outs)
            finally: set_width(j, 3, old)
            d['forks'][str(j)] = dict(L=rec[j], dt=f['dt'])
        t.append(d); del outs; torch.cuda.empty_cache()
    return dict(rows=t, step_s_full=sum(x['t_full'] - x['t_prefill'] for x in t) / sum(x['N'] - 1 for x in t), peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30)
sta('timing', timing)

def ceiling():
    o = {}; N = 128; r1 = replay(rows[0], N); r1b = replay(rows[0], N); o['rows1_s'] = r1b['dt']
    rb = fdecode([(x['prompt_ids'], x['gen_ids']) for x in rows[:16]], N); o['rows16_s'] = rb['dt']
    o['speedup_16_rows_vs_16_single'] = 16 * r1b['dt'] / rb['dt']; o['note'] = 'same plan in all 16 rows: an upper bound for per-row-plan batching (per-row widths are not implemented in the codec)'
    return o
sta('ceiling', ceiling)

def projection():
    mv = R['stages']['moves']; tm = R['stages']['timing']; ce = R['stages'].get('ceiling', {}); rows_t = tm['rows']
    step = tm['step_s_full']; js = [1, 6, 12, 18, 23]; den = sum(x['t_full'] - x['t_prefill'] for x in rows_t)
    frac = {j: sum(x['forks'][str(j)]['dt'] - x['t_prefill'] for x in rows_t) / den for j in js}
    def fr(j):
        if j <= js[0]: return frac[js[0]]
        for a, b in zip(js, js[1:]):
            if j <= b: return frac[a] + (frac[b] - frac[a]) * (j - a) / (b - a)
        return frac[js[-1]]
    T = 8047; out = dict(step_s=step, frac_by_layer=frac, tokens_per_rollout=T, moves=mv['moves_per_iteration'])
    share = sum(n * fr(int(j)) for j, n in ((int(k), v) for k, v in mv['per_layer'].items()))
    noshare = mv['moves_per_iteration']
    out['batch1_shared_gpu_h_per_iter'] = share * 256 * T * step / 3600; out['batch1_noshare_gpu_h_per_iter'] = noshare * 256 * T * step / 3600
    out['batch1_shared_gpu_h_two_iters'] = 2 * out['batch1_shared_gpu_h_per_iter']
    sp = ce.get('speedup_16_rows_vs_16_single', 1.0); out['batched16_ceiling_speedup'] = sp
    out['lower_bound_two_iters_batched_ceiling'] = out['batch1_shared_gpu_h_two_iters'] / max(sp, 1.0)
    out['lower_bound_two_iters_at_production_3996_tok_s'] = 2 * share * 256 * T / 3996 / 3600
    out['gate_gpu_h_two_iters'] = 18.0
    return out
sta('projection', projection)
R['status'] = 'done'; save()
print('[fork174] done', flush=True)
