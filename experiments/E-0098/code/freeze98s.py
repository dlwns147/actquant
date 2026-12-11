"""freeze98s.py (exec_8) = freeze98.py with a sharded state-row loop; it writes ONLY <out>/state_scores.shard<k>.jsonl (never rows.json / challenger.json) and exits after the loop.
--shard k/n: the batches are those of the full job list (= the main run's batches when it started with an empty cache), index % n == k, highest index first; a batch whose keys are all in <out>/state_scores*.jsonl is skipped (re-read before each batch),
otherwise the whole batch is scored (same composition) and only the keys still absent are appended.  --check <json>: batch-invariance check (see check() below), writes <json> only.
E-0098 exec_2 step 4: teacher-forced mean dNLL of every memory-matched row on the 48 calibration traces (E-0097 calib48 fp traces; dNLL = mean over traces of the per-trace mean over ALL generated tokens of lp_fp - lp_row, nats / token,
W4 awqclipstd weights, fp32 state; same rule and trace set as E-0097 results/scores/long_dnll.json) and the frozen challenger C (prereg: lowest dNLL among A2-A6 and S1-S4, ties -> fewer bytes).
Rows are built from results/sens/sens.json (sens98.py) by the allocators of rows98.py. Written to results/freeze/: rows.json (every row: pick, bytes, dNLL, per-trace dNLL, generation path), search_a2.jsonl (KVTuner search), challenger.json (also copied to results/challenger.json).
State rows S1-S4 (exec_3, state98.py: decode-stepped state codec, several (trace, KV) rows per pass): S1-S3 are paired with uniform KV3 and every A2-A6 pick that fits the bytes the codec frees; S4 = the HybridQuant uniform (KV, state) cells that fit Tc.
Each pairing is chosen by the same dNLL rule. The A rows must be on disk first (--merge). Per-(row, pairing, trace) values are cached in <out>/state_scores.jsonl (a killed job resumes).
results/challenger.json is written only when every row is scored on every trace; before that <out>/challenger.json lists what is missing.
Usage: freeze98.py [--tiny] [--rows a1..a6,s1..s4] [--limit n_traces] [--search-every k] [--batch-rows n] [--allow-missing]; --tiny = CPU smoke on a random 16-layer model (8 attention layers) with random traces and a random sens.json."""
import argparse, json, os, sys, time, random, itertools
import torch
import rows98 as R, score98 as S8
ap = argparse.ArgumentParser(); ap.add_argument('--tiny', action='store_true'); ap.add_argument('--rows', default='a1,a2,a3,a4,a5,a6'); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--search-every', type=int, default=4); ap.add_argument('--out', default=None); ap.add_argument('--max-cfgs', type=int, default=0); ap.add_argument('--sens', default=None); ap.add_argument('--merge', default=''); ap.add_argument('--batch-rows', type=int, default=16); ap.add_argument('--allow-missing', action='store_true')
ap.add_argument('--seal-cfgs', default=''); ap.add_argument('--shard', default='0/1'); ap.add_argument('--check', default=''); ap.add_argument('--check-state', default=''); ap.add_argument('--check-batch', type=int, default=-1); ap.add_argument('--check-single', default=''); a = ap.parse_args(); E98 = os.environ['E98']; OUT = a.out or (E98 + ('/results/freeze_tiny' if a.tiny else '/results/freeze')); os.makedirs(OUT, exist_ok=True)
ROWS = set(a.rows.split(','))      # '--rows none' only re-applies the rule to the rows already on disk / merged

TOK = None
def build():
    global TOK
    if a.tiny:
        torch.set_num_threads(1)
        import transformers as T
        from transformers import AutoConfig
        c = AutoConfig.from_pretrained(os.environ['M4B']); tc = c.text_config
        tc.hidden_size = 128; tc.intermediate_size = 256; tc.num_hidden_layers = 16; tc.layer_types = (['linear_attention'] + ['full_attention']) * 8
        tc.num_attention_heads = 4; tc.num_key_value_heads = 2; tc.head_dim = 64; tc.linear_num_key_heads = 2; tc.linear_num_value_heads = 4; tc.linear_key_head_dim = 32; tc.linear_value_head_dim = 32; tc.vocab_size = 300
        torch.manual_seed(0); m = T.Qwen3_5ForCausalLM(tc).to(torch.bfloat16).eval()
        for p in m.parameters(): p.data.normal_(0, 0.08); p.requires_grad_(False)
        att = [i for i, t in enumerate(tc.layer_types) if t == 'full_attention']; rng = random.Random(0)
        tr = [dict(id=f't{i}', L=70, ids=[rng.randrange(300) for _ in range(70 + n)], hit_cap=False) for i, n in enumerate((260, 330, 420))]
        j = {str(jj): {str(w): dict(K=0.05 * (5 - w) * (1 + 0.1 * jj), V=0.03 * (5 - w) * (1 + 0.05 * jj)) for w in (2, 3, 4)} for jj in range(8)}
        kvt = {str(jj): {f'{k},{v}': (0.5 + 0.1 * jj) * 0.5 ** k * 2 + (0.3 + 0.05 * jj) * 0.5 ** v for k in (2, 3, 4) for v in (2, 3, 4)} for jj in range(8)}
        sens = dict(taylor=j, kvtuner_err=kvt, ma_curve=[2.0 / (1 + k) for k in range(9)], n_samples=0); return m, att, tr, sens
    import sens98 as S, hyb93b as H
    rows = [json.loads(l) for l in open('/SSD/actquant_rloop/E-0097/calib/fp.jsonl')]; its = {x['id']: x for x in json.load(open(os.environ['E97'] + '/results/items/calib48.json'))}
    model, tok = S.load_model(); TOK = tok; att = H.Engine(model).att; tr = []
    for r in rows:
        pid = tok(tok.apply_chat_template([{'role': 'user', 'content': its[r['id']]['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
        assert len(pid) == r['prompt_len']; tr.append(dict(id=r['id'], L=len(pid), ids=pid + r['gen_ids'], hit_cap=r['hit_cap']))
    return model, att, tr, json.load(open(a.sens or (E98 + '/results/sens/sens.json')))
if ROWS == {'none'} and not a.tiny: model, att, TR, SENS = None, list(range(R.NL)), [None] * 48, json.load(open(a.sens or (E98 + '/results/sens/sens.json')))      # rule only: no model, no GPU
else: model, att, TR, SENS = build()
assert len(att) == R.NL, att
if a.limit: TR = TR[:a.limit]
print('traces', len(TR), 'att', att, flush=True)
LPFP = {}
def lpfp(i):
    if i not in LPFP: LPFP[i] = S8.lp_pass_cfg(model, TR[i]['ids'], TR[i]['L'], {}).cpu()
    return LPFP[i]
def dnll(specs_of, idx=None, per=False):
    idx = list(range(len(TR))) if idx is None else idx; d = []
    for i in idx:
        t = TR[i]; lp = S8.lp_pass_cfg(model, t['ids'], t['L'], specs_of(t)).cpu(); d.append(float((lpfp(i) - lp).mean()))
    return (sum(d) / len(d), d) if per else sum(d) / len(d)
st = lambda K, V: (lambda t: S8.specs_static(att, K, V))
rows = json.load(open(OUT + '/rows.json')) if os.path.exists(OUT + '/rows.json') else {}; t00 = time.time()
for d_ in [x for x in a.merge.split(',') if x]: rows.update(json.load(open(d_ + '/rows.json')))      # rows scored by other invocations (e.g. A6 on a second GPU)
def done(name, **kw): rows[name] = kw; json.dump(rows, open(OUT + '/rows.json', 'w'), indent=1); print(name, {k: v for k, v in kw.items() if k in ('dnll', 'bytes_gib', 'pick')}, f'{time.time() - t00:.0f}s', flush=True)
tay = SENS['taylor']; sens_w = lambda ws: [{w: tay[str(j)][str(w)]['K'] + tay[str(j)][str(w)]['V'] for w in ws} for j in range(R.NL)]
p1 = json.load(open(R.X + '/picks/Tc_1_uniform.json')); p6 = json.load(open(R.X + '/picks/Tc_6_progressive.json'))
if 'a1' in ROWS:
    d, per = dnll(st(p1['K'], p1['V']), per=True); done('A1', pick=dict(K=p1['K'], V=p1['V']), bytes=R.peak(R.kvbytes(p1['K'], p1['V'])), bytes_gib=R.peak(R.kvbytes(p1['K'], p1['V'])) / R.GiB, dnll=d, per_trace=per, gen_path='packed engine97 (E-0097 arm 1)', candidate=False)
if 'a4' in ROWS:
    s = p6['s']; d, per = dnll(lambda t: S8.specs_chain(att, [[4, 2]] * R.NL, [[t['L'] + s]] * R.NL), per=True)
    done('A4', pick=dict(s=s, T4=p6['T4']), bytes=p6['modeled_peak_bytes'], bytes_gib=p6['modeled_peak_gib'], dnll=d, per_trace=per, gen_path='packed engine97pg (E-0097 arm 6)', candidate=True, note='E-0078 progressive 4->2; switch after s generated tokens')
if 'a2' in ROWS:
    err = {j: {tuple(map(int, k.split(','))): v for k, v in SENS['kvtuner_err'][str(j)].items()} for j in range(R.NL)}
    pr = R.kvtuner_prune(err); groups = R.kvtuner_cluster(err, pr, 4); cfgs = R.kvtuner_configs(groups, pr); sub = list(range(0, len(TR), a.search_every)); print('KVTuner: pruned', pr, 'groups', groups, 'fitting configs', len(cfgs), 'search traces', len(sub), flush=True)
    if a.max_cfgs: cfgs = cfgs[::max(1, len(cfgs) // a.max_cfgs)][:a.max_cfgs]
    cache = {}; fn = OUT + '/search_a2.jsonl'
    if os.path.exists(fn): cache = {(tuple(r['K']), tuple(r['V'])): r['dnll_search'] for r in map(json.loads, open(fn))}
    for K, V, by in cfgs:
        if (tuple(K), tuple(V)) in cache: continue
        d = dnll(st(K, V), sub); cache[(tuple(K), tuple(V))] = d; open(fn, 'a').write(json.dumps(dict(K=K, V=V, bytes=by, dnll_search=d, n_traces=len(sub))) + '\n')
    best = min(cfgs, key=lambda c: (round(cache[(tuple(c[0]), tuple(c[1]))], 12), c[2])); K, V, by = best; d, per = dnll(st(K, V), per=True)
    done('A2', pick=dict(K=K, V=V, groups=groups, pruned={j: pr[j] for j in range(R.NL)}), bytes=R.peak(by), bytes_gib=R.peak(by) / R.GiB, dnll=d, per_trace=per, search_dnll=cache[(tuple(K), tuple(V))], n_search_configs=len(cfgs), gen_path='packed engine97 (per-layer K / V widths)', candidate=True)
if 'a3' in ROWS:
    F, v, by = R.pm_kvq_alloc(sens_w((2, 4)), (2, 4)); sched = [R.pm_schedule(f) for f in F]
    ws = [[w for w, _ in s_] for s_ in sched]; until = [[u for _, u in s_[:-1]] for s_ in sched]
    d, per = dnll(lambda t: S8.specs_chain(att, ws, until), per=True)
    done('A3', pick=dict(F=F, schedule={j: sched[j] for j in range(R.NL)}, sens_obj=v), bytes=R.peak(R.kvbytes(F, F)), bytes_gib=R.peak(R.kvbytes(F, F)) / R.GiB, dnll=d, per_trace=per, gen_path='QUALITY-ONLY fake path (aliased 16 -> 8 -> 4 -> F shrink is not a packed-engine layout; engine has no 8 / 16-bit pool)', candidate=True,
         note='PM-KVQ minus: channel reparameterization with positional interpolation (engine uses the Hadamard rotation), INT16 first token (sink); window = engine ring; group 32 not 128')
    pk = R.pm_packed_alloc(sens_w((2, 4)))
    if pk is None: done('A3p', pick=None, infeasible=True, kv_budget_gib=R.KVCAP / R.GiB, candidate=False, gen_path='engine98pg (not built at this tier)')
    else:
        Fp, s, T4, by, vp = pk; d, per = dnll(lambda t: {att[j]: (dict(kind='static', bk=4, bv=4) if Fp[j] == 4 else dict(kind='chain', ws=[4, 2], until=[t['L'] + s])) for j in range(R.NL)}, per=True)
        done('A3p', pick=dict(F=Fp, s=s, T4=T4, sens_obj=vp, aliased_pick_F=F, aliased_pick_packed_bytes_gib=(R.pm_packed_cost(F, None, [((1414 + s + 128 + 1023) // 1024) * 1024] * R.NL) + 105 * 2 ** 20) / R.GiB), bytes=R.peak(by), bytes_gib=R.peak(by) / R.GiB, dnll=d, per_trace=per,
             gen_path='packed engine98pg (per-layer F; non-aliased buffers; GPU-untested)', candidate=True, note='PM-KVQ allocation re-solved with the packed byte model: layers with final width 2 also hold a 4-bit set')
if 'a5' in ROWS:
    best, cands = R.ma_alloc(sens_w((2, 3, 4)), SENS['ma_curve'], ks=(0, 1, 2, 4, 8)); bits, k = best['layer_bits'], best['k']
    d, per = dnll(lambda t: {att[j]: dict(kind='keepma', bk=bits[j], bv=bits[j], kper=k) for j in range(R.NL)}, per=True)
    done('A5', pick=dict(layer_bits=bits, k_per_group128=k, candidates=[{x: c[x] for x in ('k', 'layer_bits', 'layer_loss', 'outlier_loss', 'outlier_mb', 'kv_bytes', 'net_gain')} for c in cands]), bytes=R.peak(best['kv_bytes']), bytes_gib=R.peak(best['kv_bytes']) / R.GiB, dnll=d, per_trace=per,
         gen_path='QUALITY-ONLY fake path (needs a sparse fp16 token store: not in engine97)', candidate=True, note='global k per layer and one 2-bit outlier curve (reference: per-layer k states and per-bit curves); repo defaults group 128, layer_weight 2.5, exchange objective')
if 'a6' in ROWS:
    fits = [c for c in R.seal_fit() if c['fits']]; best = None
    if a.seal_cfgs: want_ = [tuple(map(int, x.split(','))) for x in a.seal_cfgs.split(';')]; fits = [c for c in fits if (c['K'], c['V']) in want_]; assert len(fits) == len(want_), ('--seal-cfgs: a width pair does not fit Tc', want_)
    elif a.tiny: fits = fits[:1]
    fn6 = OUT + '/seal_scores.jsonl'; c6 = {(r['K'], r['V'], r['id'], r['n']): r['dnll'] for r in map(json.loads, open(fn6))} if os.path.exists(fn6) else {}
    def seal_per(K, V, idx):      # per-trace dNLL, cached: a killed job resumes
        sp = lambda t: {att[j]: dict(kind='seal', K=K, V=V, **(dict(T=64) if a.tiny else {})) for j in range(R.NL)}      # tiny head_dim 64
        for i in idx:
            key = (K, V, TR[i]['id'], len(TR[i]['ids']))
            if key not in c6:
                t0 = time.time(); c6[key] = dnll(sp, [i]); open(fn6, 'a').write(json.dumps(dict(K=K, V=V, id=key[2], n=key[3], dnll=c6[key], sec=time.time() - t0)) + '\n'); print('seal', K, V, key[2], key[3], 'tokens', c6[key], f'{time.time() - t0:.0f}s', flush=True)
        return [c6[(K, V, TR[i]['id'], len(TR[i]['ids']))] for i in idx]
    full = list(range(min(len(TR), 2) if a.tiny else len(TR))); sub6 = full[::a.search_every] if a.seal_cfgs else full      # --seal-cfgs: pick on every k-th trace (as A2), the winner on all
    for c in fits:
        per = seal_per(c['K'], c['V'], sub6); c.update(dnll_search=sum(per) / len(per), n_search_traces=len(sub6))
        if best is None or (round(c['dnll_search'], 12), c['kv_gib']) < (round(best['dnll_search'], 12), best['kv_gib']): best = c
    per = seal_per(best['K'], best['V'], full); d = sum(per) / len(per)
    done('A6', pick=dict(K=best['K'], V=best['V'], fitting=fits), bytes=R.peak(best['kv_gib'] * R.GiB), bytes_gib=R.peak(best['kv_gib'] * R.GiB) / R.GiB, dnll=d, per_trace=per,
         gen_path='QUALITY-ONLY fake path (official sealkv_hf simulator; trellis search = seal98.quantize, exec_4: exact tail-biting Viterbi in PyTorch, symbols equal to sealkv.trellis_ref)', candidate=True)
# ---- state rows S1-S4 (state98.py)
STATE_ROWS = dict(s1='S1_PACE48', s2='S2_GGA_PW', s3='S3_GGA44', s4='S4_HybridQuant'); PAIR_KV = ('A2', 'A3', 'A3p', 'A4', 'A5', 'A6')
def state_score(state, label, pick, hq, jobs_out):
    """queue one pairing on every trace: jobs_out[state][cache key] = (trace index, row). The key hashes the row's specs, so identical pairings (e.g. A3p = A4) are scored once."""
    keys = []; kvn = label.split('+')[0]
    for i, t in enumerate(TR):
        row = dict(ids=t['ids'], L=t['L'], specs=S98.kv_specs(kvn, pick, att, t['L']), hq=hq)
        sig = hashlib.sha1(json.dumps([sorted(row['specs'].items()), hq, a.tiny], sort_keys=True).encode()).hexdigest()[:12]
        key = f'{state}|{t["id"]}|{len(t["ids"])}|{sig}'; keys.append(key); jobs_out.setdefault(state, {})[key] = (i, row)
    return keys
def read_keys(path):      # complete lines only (another process may be appending)
    if not os.path.exists(path): return {}
    return {r['key']: r['dnll'] for r in (json.loads(l) for l in open(path) if l.endswith('\n'))}
def make(state):
    if not state.startswith('S'): return None
    return S98.make_method(state, model, TOK)
def plan_batches(js):
    todo = [(k, i, row) for k, (i, row) in js.items()]
    return todo, S98.batches([j[2] for j in todo], a.batch_rows)
def score(state, method, todo, g):
    lps = S98.lp_batch(model, [todo[x][2] for x in g], state, method)
    return {todo[x][0]: float((lpfp(todo[x][1]) - lp).mean()) for x, lp in zip(g, lps)}
def check(jobs, fn):
    """one batch of the plan (--check-batch, negative = from the end; its rows then alone: --check-single = positions in the batch), or, with --check-batch omitted and --check-single 'main',
    the shortest row the MAIN run has already scored (in its 16-row batch) rescored alone."""
    state = a.check_state; todo, groups = plan_batches(jobs[state]); main = read_keys(fn); method = make(state); res = dict(state=state, batch_rows=a.batch_rows, n_batches=len(groups), rows=[])
    def dec(x): return len(todo[x][2]['ids']) - todo[x][2]['L']
    def save(): json.dump(res, open(a.check, 'w'), indent=1)
    if a.check_single == 'main':
        x = min((x for x in range(len(todo)) if todo[x][0] in main), key=lambda x: (dec(x), x)); lpfp(todo[x][1]); t0 = time.time(); alone = score(state, method, todo, [x]); k = todo[x][0]
        res['rows'].append(dict(key=k, decode_tokens=dec(x), main_batched=main[k], alone=alone[k], equal=main[k] == alone[k], sec_alone=time.time() - t0)); save(); print(res['rows'][-1], flush=True); return
    g = groups[a.check_batch]
    for x in g: lpfp(todo[x][1])
    t0 = time.time(); batched = score(state, method, todo, g); res.update(batch_index=a.check_batch % len(groups), batch_size=len(g), sec_batch=time.time() - t0, batched=batched); save(); print('batched', len(g), f'{res["sec_batch"]:.0f}s', flush=True)
    for p in map(int, a.check_single.split(',')):
        x = g[p]; k = todo[x][0]; t0 = time.time(); alone = score(state, method, todo, [x])
        res['rows'].append(dict(key=k, pos_in_batch=p, decode_tokens=dec(x), batched=batched[k], alone=alone[k], equal=batched[k] == alone[k], sec_alone=time.time() - t0)); save(); print(res['rows'][-1], flush=True)
def state_run(jobs, cache, fn):
    k_, n_ = map(int, a.shard.split('/')); assert 0 <= k_ < n_; out = fn[:-len('.jsonl')] + f'.shard{k_}.jsonl'
    def present():
        d = {}
        for p in sorted(glob.glob(fn[:-len('.jsonl')] + '*.jsonl')): d.update(read_keys(p))
        return d
    known = {k for js in jobs.values() for k in js}; alien = [k for k in read_keys(fn) if k not in known]
    assert not alien, ('main cache holds keys this plan does not build', alien[:3])
    for state, js in jobs.items():
        todo, groups = plan_batches(js); have = present(); main = read_keys(fn)
        in_main = [n for n, g in enumerate(groups) if all(todo[x][0] in main for x in g)]
        assert sum(todo[x][0] in main for g in groups for x in g) == sum(len(groups[n]) for n in in_main), 'main cache is not a union of whole planned batches'
        mine = [n for n in range(len(groups)) if n % n_ == k_ and any(todo[x][0] not in have for x in groups[n])][::-1]
        print(f'{state}: {len(todo)} rows, {len(groups)} batches; in main: {in_main}; shard {k_}/{n_} order: {mine}', flush=True)
        if not mine: continue
        method = make(state)
        for i in sorted({todo[x][1] for n in mine for x in groups[n]}): lpfp(i)
        for n in mine:
            g = groups[n]; have = present()
            if all(todo[x][0] in have for x in g): print(f'  {state} batch {n + 1}/{len(groups)}: already present, skipped', flush=True); continue
            t0 = time.time(); res = score(state, method, todo, g); have = present()
            for key, v in res.items():
                if key not in have: open(out, 'a').write(json.dumps(dict(key=key, dnll=v)) + '\n')
                else: print(f'  duplicate {key}: here {v!r}, on disk {have[key]!r}, equal {v == have[key]}', flush=True)
            print(f'  {state} batch {n + 1}/{len(groups)}: {len(g)} rows, {time.time() - t0:.0f}s', flush=True)
want = [STATE_ROWS[k] for k in ('s1', 's2', 's3', 's4') if k in ROWS]
if want or 'floor' in ROWS:
    import glob, hashlib, state98 as S98
    assert want and ROWS <= {'s1', 's2', 's3', 's4'}, 'freeze98s scores state rows only'
    fn = OUT + '/state_scores.jsonl'; cache = {r['key']: r['dnll'] for r in map(json.loads, open(fn))} if os.path.exists(fn) else {}
    jobs, plan = {}, {}
    if 'floor' in ROWS:      # uniform KV3, no state codec: chunk kernel vs token-stepped recurrence (the float gap every codec row carries and the A rows do not)
        for st_ in ('fp32', 'fp32_stepped'): plan['floor/' + st_] = state_score(st_, 'U3', None, None, jobs)
    for name in want:
        if name == 'S4_HybridQuant':
            plan[name] = []
            for c in [c for c in R.hq_cells() if c['fits']]:
                state, hq = ('fp32', None) if c['state_bits'] == 16 else ('HQ', (c['state_bits'], c['ef'])); label = f'U{c["kv_bits"]}+S{c["state_bits"]}' + ('ef' if c['ef'] else '')
                plan[name].append(dict(label=label, kv_pick=None, state=dict(bits=c['state_bits'], ef=c['ef']), bytes=c['peak_bytes'], keys=state_score(state, label, None, hq, jobs)))
            continue
        missing = [k for k in PAIR_KV if k not in rows]
        if missing and not a.allow_missing: sys.exit(f'{name}: KV rows {missing} not on disk (score them first or --merge their folder; --allow-missing for a smoke only)')
        budget = R.kv_budget_with_state(name); cands = [('U3', None, R.kvbytes([3] * R.NL, [3] * R.NL))] + [(k, rows[k]['pick'], rows[k]['bytes'] - R.CONST) for k in PAIR_KV if k in rows and rows[k].get('pick')]
        plan[name] = [dict(label=k, kv_pick=pk, bytes=R.CONST - R.STATE_FP32 + R.state_bytes(name) + kv, keys=state_score(name, k, pk, None, jobs)) for k, pk, kv in cands if kv <= budget + 1]
        plan[name + '/skipped'] = dict(no_fit=[k for k, _, kv in cands if kv > budget + 1], missing=missing)
    if a.check: check(jobs, fn); print('DONE', f'{time.time() - t00:.0f}s'); sys.exit(0)
    state_run(jobs, cache, fn); print('DONE', f'{time.time() - t00:.0f}s'); sys.exit(0)
sys.exit('freeze98s: no state rows requested')
