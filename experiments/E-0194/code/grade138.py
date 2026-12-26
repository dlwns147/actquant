"""grade138.py end | grade ARM (container; ARM = S | D | P | J): step 138, 634 items, natural end, cap 16,384. Reads every finished piece d38ARM_*.jsonl (whole parts, halves, thirds), one text an item. end = the end rule of every arm (a text that stopped inside the thinking gets </think> in place of its end token and goes on) -> E-0191/specs/e35_d38ARM.json; grade -> results/pu_d38ARM_{math,zebra}.jsonl (as grade135.py). No score printed"""
import os, sys, json, glob, subprocess
A = '/SSD/actquant_rloop/'; O = A + 'E-0194/b/'; S = A + 'E-0191/specs/'; TE = 248069; CAP = 16384; J = lambda f: map(json.loads, open(f)); w, a = sys.argv[1:3]; assert a in 'SDPJ'; eo = O + f'e35_d38{a}.jsonl'; sp = S + f'e35_d38{a}.json'
I = {x['group'] for k in range(14) for x in json.load(open(S + f'bd38S_{k:02d}.json'))['rows']}; X = {}; R = {}; d = None
for f in sorted(glob.glob(O + f'd38{a}_*.jsonl')):
    if not os.path.exists(f + '.info.json'): continue
    b = os.path.basename(f)[:-6]; d = json.load(open(S + f'b{b}.json')); r = list(J(f)); assert len(r) == len(d['rows']), b
    for x in d['rows']: X[x['rid']] = x
    for q in r: assert q['group'] not in R, (b, q['group']); R[q['group']] = q
assert set(R) == I and len(I) == 634, (len(R), 'of 634 items')
for q in R.values(): assert q['seed'] == X[q['rid']]['seed'] and (q['stopped'] or len(q['gen']) == CAP), (q['rid'], len(q['gen']))
inside = lambda q: q['stopped'] and TE not in q['gen']
if w == 'end':
    V = []
    for q in R.values():
        if inside(q): h = list(q['gen']); assert h[-1] in (248044, 248046), h[-1]; h[-1] = TE; V.append(dict(X[q['rid']], rid=q['rid'] + 'e', hist=h, t_b=len(h)))
    print('ended inside the thinking', len(V), 'of', len(R))
    if V: json.dump(dict(d, rows=V), open(sp, 'w'))
else:
    from transformers import AutoTokenizer
    T = AutoTokenizer.from_pretrained(A + 'models/q35_4b_w4awqclipstd_bf16'); need = sum(map(inside, R.values())); E = {r['rid']: r for r in J(eo)} if need else {}; W = {}; assert len(E) == need, 'end rule not run'
    for g0, r in R.items():
        q = r; g = r['gen']
        if inside(r): q = E[r['rid'] + 'e']; t = len(g); assert q['gen'][:t - 1] == g[:t - 1] and q['gen'][t - 1] == TE; g = q['gen']
        m = r['meta']; W.setdefault(m['task'], []).append(dict(model='hybrid', bench=m['task'], task=m['task'], arm='d38' + a, seed=r['seed'], id=g0, idx=m['idx'], gold=m['gold'], gen_ids=g, hit_cap=not q['stopped'], prompt_len=0, n_tokens=len(g), n_gen=len(g), text=T.decode(g, skip_special_tokens=False)))
    for t, x in W.items():
        p = O + f'results/rows_d38{a}_{t}.jsonl'; open(p, 'w').writelines(json.dumps(y) + '\n' for y in x); subprocess.run([sys.executable, A + 'E-0169/p3/score169.py', p, '--task', t, '--out', O + f'results/pu_d38{a}_{t}.jsonl'], check=True, stdout=subprocess.DEVNULL)
    print('graded', a, len(R), 'with end rule', need)
