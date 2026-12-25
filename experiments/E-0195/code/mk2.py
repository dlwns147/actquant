"""E-0195 step 2 specs (plan.md): PM-KVQ whole from the first token (p185, p159: 256 texts, recorded seeds) and lowering by age without a restart (u185, u159: recorded text forced to the cut, recorded seed). usage: mk2.py REC_DIR QTOPICS_SPECS OUT"""
import json, glob, sys, copy
O, S, D = sys.argv[1:4]; C = 32768; K4 = [[0, 16, 16], [128, 4, 4]]; BL = {'mt63_138', 'mt63_226'}; P = {}; Q = []; U = {185: [], 159: []}
for s, p in ((1, 'kn_1?'), (2, 'kn_3?')):      # prompts and seeds: the rows of the static arms (same seeds as the recorded 4-bit texts)
    for f in sorted(glob.glob(f'{S}/{p}.json')):
        d = json.load(open(f)); plan = d['plan']; P.update({(s, r['meta']['unit']): r for r in d['rows'] if r['meta']['task'] == 'math5' and r['meta']['unit'] not in BL})
assert len(P) == 256; REC = {}
for s, p in ((1, 'kn_c?'), (2, 'kk_e?')):
    for f in sorted(glob.glob(f'{O}/{p}.jsonl')):
        for r in map(json.loads, open(f)): REC[s, r['meta']['unit']] = r
for f in glob.glob(S + '/dy_o?.json'): BUD = json.load(open(f))['rows'][0]['meta']['bud']
B = {185: (185000000, 20992), 159: (BUD, 17920)}; FIN = {185: [2] * 7 + [4], 159: [2] * 8}; bad = 0
row = lambda k, a, **m: dict(P[k], rid=f'{a}_{k[1]}_s{k[0]}', group=k[1], hist=[], t_b=1, after='free', seed=REC[k]['seed'], n_end=C, meta=dict({x: P[k]['meta'][x] for x in ('item', 'task', 'unit', 'gold')}, seed_no=k[0], arm=a, L=len(P[k]['prompt_ids']), P=0, kv=K4, **m))
for k in sorted(P):
    bad += P[k]['seed'] != REC[k]['seed']
    for b in (185, 159):
        Q.append((b, row(k, f'P{b}', pmk=dict(fin=FIN[b], nb=260))))
        g = REC[k]['gen'][:C]; bud, cut = B[b]; c = cut - len(P[k]['prompt_ids'])
        if len(g) > c + 128: r = row(k, f'U{b}', codec='kvarn', bud=bud, order='old', rr='merge'); r.update(hist=g[:c], t_b=c); r['meta']['cut'] = c; U[b].append(r)
w = lambda n, R: json.dump(dict(plan=plan, rows=R), open(f'{D}/{n}.json', 'w')); print('static seeds that differ from the recorded:', bad, '| 159 budget', BUD)
for b in (185, 159):
    R = [r for x, r in Q if x == b]; n = 6; [w(f'p{b}_{j}', R[j::n]) for j in range(n)]; n = -(-len(U[b]) // 40); [w(f'u{b}_{j}', U[b][j::n]) for j in range(n)]; print(b, 'PM-KVQ rows', len(R), 'by-age rows', len(U[b]), 'sets', n)
R = [copy.deepcopy(r) for x, r in Q[:6]]
for r in R: r['n_end'] = 900; r['rid'] += '_w'; r['meta']['pmk']['nb'] = 9
w('psmoke', R); print('MK2 DONE')
