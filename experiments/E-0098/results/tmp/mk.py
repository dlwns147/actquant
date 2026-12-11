src = open('code/freeze98.py').read()
def sub(old, new):
    global src
    assert src.count(old) == 1, old
    src = src.replace(old, new)
sub('"""E-0098 exec_2 step 4:', '''"""freeze98s.py (exec_8) = freeze98.py with a sharded state-row loop; it writes ONLY <out>/state_scores.shard<k>.jsonl (never rows.json / challenger.json) and exits after the loop.
--shard k/n: the batches are those of the full job list (= the main run's batches when it started with an empty cache), index % n == k, highest index first; a batch whose keys are all in <out>/state_scores*.jsonl is skipped (re-read before each batch),
otherwise the whole batch is scored (same composition) and only the keys still absent are appended.  --check <json>: batch-invariance check (see check() below), writes <json> only.
E-0098 exec_2 step 4:''')
sub("ap.add_argument('--seal-cfgs', default=''); a = ap.parse_args()", "ap.add_argument('--seal-cfgs', default=''); ap.add_argument('--shard', default='0/1'); ap.add_argument('--check', default=''); ap.add_argument('--check-state', default=''); ap.add_argument('--check-batch', type=int, default=-1); ap.add_argument('--check-single', default=''); a = ap.parse_args()")
i0 = src.index('def state_run(jobs, cache, fn):'); i1 = src.index("want = [STATE_ROWS[k]")
src = src[:i0] + '''def read_keys(path):      # complete lines only (another process may be appending)
    if not os.path.exists(path): return {}
    return {r['key']: r['dnll'] for r in (json.loads(l) for l in open(path) if l.endswith('\\n'))}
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
                if key not in have: open(out, 'a').write(json.dumps(dict(key=key, dnll=v)) + '\\n')
                else: print(f'  duplicate {key}: here {v!r}, on disk {have[key]!r}, equal {v == have[key]}', flush=True)
            print(f'  {state} batch {n + 1}/{len(groups)}: {len(g)} rows, {time.time() - t0:.0f}s', flush=True)
''' + src[i1:]
sub("    import hashlib, state98 as S98\n", "    import glob, hashlib, state98 as S98\n    assert want and ROWS <= {'s1', 's2', 's3', 's4'}, 'freeze98s scores state rows only'\n")
sub("    state_run(jobs, cache, fn)\n", "    if a.check: check(jobs, fn); print('DONE', f'{time.time() - t00:.0f}s'); sys.exit(0)\n    state_run(jobs, cache, fn); print('DONE', f'{time.time() - t00:.0f}s'); sys.exit(0)\n")
src = src[:src.index("    if 'floor' in ROWS:\n        pc, ps")] + "sys.exit('freeze98s: no state rows requested')\n"
open('code/freeze98s.py', 'w').write(src)
