"""grade135.py end | grade (container): step 135, exact state (SX) on track kv's 183 items x 2 seeds, 8 parts d35SX_0k. end = the end rule of every arm (a text that stopped inside the thinking gets </think> in place of its end token and goes on) -> E-0191/specs/e35_d35SX.json; grade -> results/pu_d35SX{0,1}_{math,zebra}.jsonl, as grade198h.py. No score printed"""
import os, sys, json, subprocess
A = '/SSD/actquant_rloop/'; O = A + 'E-0194/b/'; S = A + 'E-0191/specs/'; TE = 248069; J = lambda f: map(json.loads, open(f)); eo = O + 'e35_d35SX.jsonl'; sp = S + 'e35_d35SX.json'
if sys.argv[1] == 'end':
    V = []; n = 0
    for k in range(8):
        assert os.path.exists(O + f'd35SX_0{k}.jsonl.info.json'), k; d = json.load(open(S + f'bd35SX_0{k}.json')); X = {x['rid']: x for x in d['rows']}
        for r in J(O + f'd35SX_0{k}.jsonl'):
            x = X[r['rid']]; h = list(r['gen']); n += 1; assert r['seed'] == x['seed'] and (r['stopped'] or len(h) == 16384)
            if r['stopped'] and TE not in h: assert h[-1] in (248044, 248046), h[-1]; h[-1] = TE; V.append(dict(x, rid=x['rid'] + 'e', hist=h, t_b=len(h)))
    assert n == 366; print('ended inside the thinking', len(V), 'of', n)
    if V: json.dump(dict(d, rows=V), open(sp, 'w'))
else:
    from transformers import AutoTokenizer
    T = AutoTokenizer.from_pretrained(A + 'models/q35_4b_w4awqclipstd_bf16'); E = {r['rid']: r for r in J(eo)} if os.path.exists(sp) else {}; W = {}; n = used = 0
    for k in range(8):
        for r in J(O + f'd35SX_0{k}.jsonl'):
            q = r; g = r['gen']; n += 1
            if r['stopped'] and TE not in g: q = E[r['rid'] + 'e']; used += 1; t = len(g); assert q['gen'][:t - 1] == g[:t - 1] and q['gen'][t - 1] == TE; g = q['gen']
            m = r['meta']; W.setdefault((m['s'], m['task']), []).append(dict(model='hybrid', bench=m['task'], task=m['task'], arm='d35SX', seed=r['seed'], id=r['group'], idx=m['idx'], gold=m['gold'], gen_ids=g, hit_cap=not q['stopped'], prompt_len=0, n_tokens=len(g), n_gen=len(g), text=T.decode(g, skip_special_tokens=False)))
    assert n == 366 and used == len(E)
    for (s, t), w in W.items():
        p = O + f'results/rows_d35SX{s}_{t}.jsonl'; open(p, 'w').writelines(json.dumps(x) + '\n' for x in w); subprocess.run([sys.executable, A + 'E-0169/p3/score169.py', p, '--task', t, '--out', O + f'results/pu_d35SX{s}_{t}.jsonl'], check=True, stdout=subprocess.DEVNULL)
    print('graded', n, 'with end rule', used)
