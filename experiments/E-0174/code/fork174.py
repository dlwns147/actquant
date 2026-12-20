"""E-0174 p2: fork-replay qualification on the E-0169 128-token chunk path (batch 1, HF prefill, reference codec, K3 KV).
usage (env as E-0172 serve169c.sh): fork174.py <rollouts.jsonl from gen174.py> <out.json> [N_TIME=16]
Replay = ONE teacher-forced prefill forward of prompt+rollout through the chunk path (piece-end state quantisation + K3 KV), then q_t = p(</think> | x_<t) on the window positions only (lm_head in blocks).
Fork at GDN layer j = decoder layers < L_j are skipped (their recorded outputs are returned), layers >= L_j run with plan P[j, h -> b'].
Checks: (A) replay twice = bit equal; (B) no-op fork == independent replay; (C) changed-width fork == independent replay of the changed plan; (D) layer-sharing time vs fork layer; (E) batched-forward ceiling; (F) move counts; (G) projection.
Writes the json after every stage (partial results survive a crash)."""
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

# ---------------------------------------------------------------- replay
OUTS = {}
def replay(ids, win, L=None, outs=None, record=False, want_h=False):
    """-> dict(q [len(win)] fp64 cpu, h_sha, dt). win = (a, b) positions t in [a, b). L: skip decoder layers < L using outs."""
    x = torch.tensor([ids], device=dev); c1 = A.make_cache(model); hs = []
    if record:
        OUTS.clear()
        for i, ly in enumerate(layers): hs.append(ly.register_forward_hook(lambda m, a, o, i=i: OUTS.__setitem__(i, o)))
    if L:
        for i in range(L): layers[i].forward = (lambda *a, _o=outs[i], **k: _o)
    sync(); t0 = time.time()
    try:
        if True:
            if eng.state_store: eng.state_store.begin_prefill()
            if getattr(eng.state_store, 'pw', None) is not None: eng.state_store.pw.layers = {}
            H._State.active = None
            h = core(input_ids=x, past_key_values=c1, use_cache=True).last_hidden_state[0]
            if eng.state_store: eng.state_store.end_prefill()
            sync(); t1 = time.time()
            a, b = win; qs = []
            for s in range(a, b, 512):
                e = min(b, s + 512); lg = lm(h[s - 1:e - 1]).float(); qs.append((lg[:, TE] - torch.logsumexp(lg, -1)).exp().double().cpu())
            q = torch.cat(qs) if qs else torch.zeros(0, dtype=torch.float64)
    finally:
        for hk in hs: hk.remove()
        if L:
            for i in range(L): del layers[i].forward
    sync(); dt = time.time() - t0
    r = dict(q=q, dt=dt, dt_fwd=t1 - t0, hlast=h[-8:].float().cpu())
    if want_h: r['h'] = h.clone()
    del c1
    return r

def set_width(j, h, b):
    bits, w = base.plan[j]; bits = bits.clone(); old = int(bits[h]); bits[h] = b; base.plan[j] = (bits, w); base._pd.clear(); return old
def base_plan_snapshot(): return {k: (v[0].clone(), v[1]) for k, v in base.plan.items()}

# ---------------------------------------------------------------- data
rows = [json.loads(l) for l in open(rollf)]
boxed_ids = {i for t, i in tok.get_vocab().items() if 'boxed' in t}
def window(row):
    g = row['gen_ids']; P = len(row['prompt_ids']); te = [i for i, t in enumerate(g) if t == TE]
    bx = [i for i, t in enumerate(g) if t in boxed_ids]
    end = P + (te[0] + 1 if te else len(g))
    if te and bx and bx[0] < te[0]: return (P + bx[0] + 1, end), True        # post-conclusion window W_r (first in-think boxed -> </think>)
    if bx: return (P + bx[0] + 1, P + len(g)), True                          # boxed but no </think>: to the rollout end (cap)
    return (max(P + 1, P + len(g) - 512), P + len(g)), False                 # no boxed: empty window by the rule; last 512 tokens only to time the lm_head part
for r in rows:
    r['ids'] = r['prompt_ids'] + r['gen_ids']; r['win'], r['has_win'] = window(r)
R['rollouts'] = [dict(id=r['id'], P=len(r['prompt_ids']), n_gen=r['n_gen'], T=len(r['ids']), think_end=r['think_end'], hit_cap=r['hit_cap'], has_boxed_window=r['has_win'], win=r['win']) for r in rows]
save()

def sta(name, fn):
    t = time.time()
    try:
        R['stages'][name] = fn(); R['stages'][name]['ok'] = True
    except Exception as e:
        R['stages'][name] = dict(ok=False, err=repr(e), tb=traceback.format_exc()[-2500:])
    R['stages'][name]['wall'] = time.time() - t; save(); print('[fork174] stage', name, R['stages'][name].get('ok'), f'{R["stages"][name]["wall"]:.0f}s', flush=True)
    return R['stages'][name]

eq = lambda a, b: bool(torch.equal(a['q'], b['q']) and torch.equal(a['hlast'], b['hlast']))
# menu neighbours of a head at width b (menu 2,3,4,6,8)
MENU = [2, 3, 4, 6, 8]
nb = lambda b: [m for m in MENU if m != b and abs(MENU.index(m) - MENU.index(b)) == 1] if b in MENU else []

# ---------------------------------------------------------------- (F) move counts
def moves():
    out = dict(per_layer={}, by_width={}); tot = 0
    for j in sorted(base.plan):
        bits = base.plan[j][0].tolist(); n = 0
        for b in bits:
            out['by_width'][str(b)] = out['by_width'].get(str(b), 0) + 1; n += len(nb(int(b)))
        out['per_layer'][str(j)] = n; tot += n
    out['moves_per_iteration'] = tot; out['heads'] = sum(len(base.plan[j][0]) for j in base.plan); return out
sta('moves', moves)

# ---------------------------------------------------------------- (A)(B)(C) oracle on the first rollout with a window
r0 = next(r for r in rows if r['has_win']) if any(r['has_win'] for r in rows) else rows[0]
def oracle():
    o = {}; ids, win = r0['ids'], r0['win']
    replay(ids[:600], (300, 500))                                           # warm
    a = replay(ids, win, record=True); outs = {i: v for i, v in OUTS.items()}
    b = replay(ids, win)
    o['A_replay_twice_equal'] = eq(a, b); o['T'] = len(ids); o['win'] = win; o['t_full'] = [a['dt'], b['dt']]; o['q_mean_win'] = float(a['q'].mean()) if len(a['q']) else None
    o['q_max'] = float(a['q'].max()) if len(a['q']) else None
    o['B_noop_fork'] = {}
    for j in (0, 3, 11, 23):
        L = rec[j]; f = replay(ids, win, L=L, outs=outs); o['B_noop_fork'][str(j)] = dict(L=L, equal=eq(a, f), dt=f['dt'], max_abs_dq=float((a['q'] - f['q']).abs().max()) if len(a['q']) else 0.0)
    o['C_changed_width_fork'] = {}
    plan0 = base.plan[0][0]
    for (j, h) in ((0, 0), (3, 5), (11, 17), (23, 31)):
        b0 = int(base.plan[j][0][h]); nbs = nb(b0)
        if not nbs: o['C_changed_width_fork'][f'{j}.{h}'] = dict(skipped=f'width {b0} has no menu neighbour'); continue
        for bn in nbs[:2]:
            old = set_width(j, h, bn)
            try:
                ind = replay(ids, win)                                          # independent replay of the changed plan (no skipping)
                f = replay(ids, win, L=rec[j], outs=outs)                       # fork: shared layers from the DB7 record
            finally: set_width(j, h, old)
            dq = (ind['q'] - a['q']).abs()
            o['C_changed_width_fork'][f'{j}.{h}:{b0}->{bn}'] = dict(fork_equals_independent=eq(ind, f), changed_vs_base_max_dq=float(dq.max()) if len(dq) else 0.0, changed_vs_base_sum_dq=float((ind['q'] - a['q']).sum()) if len(dq) else 0.0)
    return o
sta('oracle', oracle)

# ---------------------------------------------------------------- (D) timing on N_TIME rollouts
def timing():
    t = []; sel = rows[:NT]
    for r in sel:
        ids, win = r['ids'], r['win']; a = replay(ids, win, record=True); outs = {i: v for i, v in OUTS.items()}; d = dict(id=r['id'], T=len(ids), t_full=a['dt'], t_fwd=a['dt_fwd'], forks={})
        for j in (1, 6, 12, 18, 23):
            b0 = int(base.plan[j][0][3]); nbs = nb(b0); bn = nbs[0] if nbs else b0
            old = set_width(j, 3, bn)
            try: f = replay(ids, win, L=rec[j], outs=outs)
            finally: set_width(j, 3, old)
            d['forks'][str(j)] = dict(L=rec[j], dt=f['dt'], dt_fwd=f['dt_fwd'])
        t.append(d); del outs; torch.cuda.empty_cache()
    return dict(rows=t, tok_per_s_full=sum(x['T'] for x in t) / sum(x['t_full'] for x in t), peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30)
sta('timing', timing)

# ---------------------------------------------------------------- (E) batched ceilings (no codec, no K3: the cheapest possible batched replay) and the codec tile cost
def ceiling():
    o = {}; CH.CK['on'] = 0
    try:
        for B, T in ((1, 4096), (4, 4096), (16, 2048)):
            x = torch.randint(1000, 20000, (B, T), device=dev)
            with torch.no_grad():
                for k in range(2):
                    c1 = A.make_cache(model); sync(); t0 = time.time(); core(input_ids=x, past_key_values=c1, use_cache=True); sync(); dt = time.time() - t0; del c1
            o[f'B{B}_T{T}'] = dict(sec=dt, tok_per_s=B * T / dt)
    finally: CH.CK['on'] = int(os.environ.get('E169_CHUNK', '128'))
    S = torch.randn(16, 32, 128, 128, device=dev); j = 0
    with torch.no_grad():
        for n in (16, 1):
            base.quantize(S[:n], j); sync(); t0 = time.time()
            for _ in range(5): base.quantize(S[:n], j)
            sync(); o[f'quantize_rows{n}_ms'] = (time.time() - t0) / 5 * 1e3
    o['quantize_calls_per_8k_replay'] = len(rec) * (8192 // 128)
    return o
sta('ceiling', ceiling)

# ---------------------------------------------------------------- (G) projection
def projection():
    mv = R['stages']['moves']; tm = R['stages']['timing']; ce = R['stages'].get('ceiling', {})
    rows_t = tm['rows']; cfull = sum(x['t_full'] for x in rows_t) / sum(x['T'] for x in rows_t)       # s/token, batch-1 full replay, incl. lm_head on the window
    js = [1, 6, 12, 18, 23]; frac = {j: sum(x['forks'][str(j)]['dt'] for x in rows_t) / sum(x['t_full'] for x in rows_t) for j in js}
    def fr(j):
        if j <= js[0]: return frac[js[0]]
        for a, b in zip(js, js[1:]):
            if j <= b: return frac[a] + (frac[b] - frac[a]) * (j - a) / (b - a)
        return frac[js[-1]]
    mean_T_ref = 8047 + 700                                                                         # E-0172 mean rollout 8,047 + prompt (~700, DeepScaleR chat prompt; measured below)
    P_mean = sum(len(r['prompt_ids']) for r in rows) / len(rows); mean_T = sum(r['n_gen'] for r in rows) / len(rows) + P_mean
    out = dict(c_full_s_per_tok=cfull, frac_by_layer=frac, mean_T_measured=mean_T, mean_T_ref=8047 + P_mean)
    for name, T in (('measured_mean_T', mean_T), ('E0172_mean_T', 8047 + P_mean)):
        s_iter = sum(n * fr(int(j)) for j, n in ((int(k), v) for k, v in mv['per_layer'].items())) * 256 * T * cfull       # all moves, 256 rollouts
        out[name] = dict(batch1_shared_gpu_h_per_iter=s_iter / 3600, batch1_shared_gpu_h_two_iters=2 * s_iter / 3600, batch1_noshare_gpu_h_two_iters=2 * mv['moves_per_iteration'] * 256 * T * cfull / 3600)
        if ce:
            sp = ce['B16_T2048']['tok_per_s'] / ce['B1_T4096']['tok_per_s']; out[name]['batched16_forward_ceiling_speedup'] = sp
            out[name]['lower_bound_gpu_h_two_iters_at_ceiling'] = 2 * s_iter / 3600 / max(sp, 1.0)
    out['gate_gpu_h_two_iters'] = 18.0
    return out
sta('projection', projection)
R['status'] = 'done'; save()
print('[fork174] done', flush=True)
