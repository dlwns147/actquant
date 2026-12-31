"""mk373.py [dry] (host, CPU, seconds): specs of step 373 for hy373.py; dry = print, write nothing
TEXTS  16, one a spec, each the W4 model's OWN output with nothing compressed (vLLM, BF16 state and KV, temperature 1, top-k 20, top-p .95), first 3,072 new tokens given to every arm; the first suitable of each file in file order, no look at any KL:
       maths      E-0191/out/f/ref_w4_0.jsonl (key gen; prompts by group from specs fL22_0a, fL22_0b), items 'ds182a|', stopped by themselves; these are DEVELOPMENT prompts, the constants w, U may stem from prompts of this pool; the groups priced in r104_0, r104_1 are left out
       KOR logic  E-0194/b/ref306_U.jsonl, kor|logic|N, stopped by itself
       puzzles    the same file, BBEH mini zebra puzzles ('There are N people next to each other in a row'): none ends within 24,576 tokens, the first 3,072 are used. The project's own ZebraLogic outputs come from the unquantised weights or an 8-bit state, so they are not this model's uncompressed text
       counters   E-0194/b/ucd318.jsonl + specs/ucd318.json (own task, prompt about 6,650 tokens)
SPLIT  verdict rq373_0 .. 7 (two of each class, RUN FIRST), calibration rq373_8 .. 15 (the other two)
ARMS   25 rows: exact; n, s at 8 6 4 3 2 bit under rule 1 (every write) and 9 (once in 9); d2 (engine dither) under both; n4/1+ = duplicate of a nearest row, s4/1+ = the same arm as s4/1 with other draws (added: a nearest duplicate repeats the same numbers, so it shows no chance)
ALSO   rq373s = smoke: the longest prompt of the calibration half, 300 tokens, all 25 rows | rq373r_0 .. 7 = optional, verdict texts with the engine's RSR (r at 5 widths x 2 rules) beside n8 as the link: hy373.py says why RSR is not in the main arms"""
import json,sys
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';S=D+'E-0191/specs/';T=3072;MODEL='/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'
L=lambda f:[json.loads(l) for l in open(D+f)]
def maths():
    P={r['group']:r for n in('fL22_0a','fL22_0b') for r in json.load(open(S+n+'.json'))['rows']};bad={r['group'] for n in('r104_0','r104_1') for r in json.load(open(S+n+'.json'))['rows']};o=[]
    for r in L('E-0191/out/f/ref_w4_0.jsonl'):
        g,m=r['group'],r['meta']
        if m['item'].startswith('ds182a|') and r['stopped'] and len(r['gen'])>=T and g not in bad: assert not P[g]['hist'],g;o.append(dict(rid='math|'+m['item'],prompt_ids=P[g]['prompt_ids'],gen=r['gen'][:T],full=len(r['gen'])))
    return o
def ref306(ok): return [dict(rid=r['id'],prompt_ids=r['prompt_ids'],gen=r['gen'][:T],full=len(r['gen'])) for r in L('E-0194/b/ref306_U.jsonl') if len(r['gen'])>=T and ok(r)]
def counters(): P={r['rid']:r['prompt_ids'] for r in json.load(open(S+'ucd318.json'))['rows']};return [dict(rid=r['rid'],prompt_ids=P[r['rid']],gen=r['gen'][:T],full=len(r['gen'])) for r in L('E-0194/b/ucd318.jsonl') if len(r['gen'])>=T]
ZEB=[f'bbeh|{i}' for i in(4,25,44,136)]
C=[ref306(lambda r:r['id'] in ZEB or any(r['id'].endswith('|'+z.split('|')[1]) and r['id'].startswith('bbeh') for z in ZEB)),maths(),ref306(lambda r:r['id'].startswith('kor|logic') and r['stopped']),counters()];N=('puzzle','maths','KOR logic','counter')
for n,c in zip(N,C): print(n,len(c),'texts of at least',T,'tokens; taken',[(x['rid'],len(x['prompt_ids']),x['full']) for x in c[:4]]);assert len(c)>=4 and len({x['rid'] for x in c[:4]})==4
A=['exact']+[f'{k}{b}/{r}' for r in '19' for b in(8,6,4,3,2) for k in 'ns']+['d2/1','d2/9','n4/1+','s4/1+'];R=['exact']+[f'r{b}/{r}' for r in '19' for b in(8,6,4,3,2)]+['n8/1','n8/9'];assert len(A)==25
X=[c[2*h+i] for h in(0,1) for i in(0,1) for c in C];cls=[n for h in(0,1) for i in(0,1) for n in N];O={}
for i,(x,k) in enumerate(zip(X,cls)): O[f'rq373_{i}']=dict(model=MODEL,T=T,cls=k,half='verdict' if i<8 else 'calibration',arms=A,rows=[dict(x,seed=i)])
for i in range(8): O[f'rq373r_{i}']=dict(O[f'rq373_{i}'],arms=R)
j=max(range(8,16),key=lambda i:len(X[i]['prompt_ids']));O['rq373s']=dict(O[f'rq373_{j}'],T=300)
if 'dry' not in sys.argv:
    for n,o in O.items(): json.dump(o,open(S+n+'.json','x'))
print(('would write' if 'dry' in sys.argv else 'written'),len(O),'specs;',[(n,o['cls'],o['rows'][0]['rid'],len(o['rows'][0]['prompt_ids'])) for n,o in O.items() if n[5]=='_' or n=='rq373s'])
