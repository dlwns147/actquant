"""step 4 specs: enforced end at T0. usage mk4.py QTOPICS_OUT QTOPICS_SPECS OUT SPECS ARM..   (arms: REC KV2 KF P159 P185 U159 U185 A17 A17F SF). rows of all arms are mixed over the sets pend<tag>_j"""
import json, glob, sys
O, S, D, W, tag = sys.argv[1:6]; T0 = 32640; TE = 248069; X = [248069,271,332,18770,21134,332,271,13682,198,59,76367,90]; BL = {'mt63_138', 'mt63_226'}
SRC = dict(REC=(O, S, ('kn_c?', 'kk_e?')), KV2=(O, S, ('kn_1?', 'kn_3?')), KF=(O, S, ('kf_2?', 'kf_3?')), P159=(D, W, ('p159_?',)), P185=(D, W, ('p185_?',)), U159=(D, W, ('u159_?',)), U185=(D, W, ('u185_?',)), A17=(D, W, ('w17_?',)), A17F=(D, W, ('wf17_?',)), SF=(D, W, ('wsf_?',)), M1=(D, W, ('a_[0-9][0-9]',)), M2=(D, W, ('a_[0-9][0-9]',))); Q = []
for a in sys.argv[6:]:
    o, w, ps = SRC[a]; n = m = 0
    for i, p in enumerate(ps, 1):
        J = {}
        for f in sorted(glob.glob(f'{w}/{p}.json')): d = json.load(open(f)); J.update({r['rid']: r for r in d['rows']})
        for f in sorted(glob.glob(f'{o}/{p}.jsonl')):
            for r in map(json.loads, open(f)):
                if r['meta']['task'] != 'math5' or r['meta']['unit'] in BL: continue
                if a in ('M1', 'M2') and r['meta']['arm'] != a: continue
                n += 1; g = r['gen'][:32768]; x = J[r['rid']]; assert x['prompt_ids'] == r['prompt_ids'] if 'prompt_ids' in r else True
                if len(g) <= T0 or TE in g[:T0]: continue
                m += 1; h = g[:T0] + X; y = dict(x, rid=f"F_{a}_{x['meta']['unit']}_s{x['meta'].get('seed_no', i)}", hist=h, t_b=len(h), after='free', n_end=len(h) + 64); y['meta'] = dict(x['meta'], arm=a, seed_no=x['meta'].get('seed_no', i), t0=T0); Q.append(y)
    print(a, 'texts', n, 'still thinking at', T0, m); plan = d['plan']
assert len({r['rid'] for r in Q}) == len(Q); N = -(-len(Q) // 42)
for j in range(N): R = Q[j::N]; json.dump(dict(plan=plan, rows=R), open(f'{W}/pend{tag}_{j}.json', 'w'))
print('rows', len(Q), 'sets', N)
