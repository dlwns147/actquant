"""mksw191.py: step 2b (partner p4). Every arm holds the plan's own accumulated state at token 2,048; 2 x 2 of the history (KV cache, conv inputs) and of what happens to later writes. EXp exact history, exact after; EXq exact history, quantised after (q_from + rsr); Ps plan history, exact after; P plan history, quantised after. EX reference. Same 32 texts as mkrep191. sw_{P}_{i} 80 rows; swsmoke 2 texts, 96 tokens, switch at 48"""
import json
D = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/'
def arms(g, t): return dict(EX=[[1, ['stopq']]], P=[[1, ['rsr']]], EXp=[[1, ['stopq']], [t, [f'inject:{g}_P:1.0']]], EXq=[[1, ['stopq']], [t, [f'q_from:{g}_P']], [t + 1, ['rsr']]], Ps=[[1, ['rsr']], [t, ['stopq']]])
def conv(src, dst, t):
    s = json.load(open(D + src + '.json')); o = []
    for x in s['rows']:
        if x['meta']['arm'] == 'EX': o += [dict(x, rid=f"{x['group']}_{a}", sched=c, klref=None if a == 'EX' else f"{x['group']}_EX", meta=dict(x['meta'], arm=a)) for a, c in arms(x['group'], t).items()]
    json.dump(dict(plan=s['plan'], rows=o), open(D + dst + '.json', 'w')); print(dst, len(o))
for p in ('HX1017', 'DB7'):
    for i in (0, 1): conv(f'rep_{p}_{i}', f'sw_{p}_{i}', 2048)
conv('rsmoke', 'swsmoke', 48)
