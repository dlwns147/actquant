"""read261.py (host): steps 260, 261, 262 by the frozen rules of mk260 / 261 / 262.py, N8 .50, main grader, items bootstrap; by task; where the texts end: closes of </think>, before any cut outside the 162 (E1), full memory inside the thinking or after it"""
import json,os,sys,numpy as np
A='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';D=A+'E-0194/b/';TE=248069;R=np.random.default_rng(261);arms=[a for a in sys.argv[1:] or ['X','XN','XG','XF3','XP','XQ'] if os.path.exists(D+f'results/side_q179b50{a}.json')]
S={a:json.load(open(D+f'results/side_q179b50{a}.json'))['rows'] for a in arms};J=sorted({i[:-2] for i in S['X']});T={'all':J,'maths':[j for j in J if S['X'][j+'#1']['task']=='math'],'puzzles':[j for j in J if S['X'][j+'#1']['task']!='math']}
P={}
for a in arms:
    P[a]={}
    for z,s in (('0','#1'),('1','#2')):
        sp={r['rid']:r for r in json.load(open(A+f'E-0191/specs/q179b50{a}{z}.json'))['rows']}
        for l in open(D+f'q179b50{a}{z}.jsonl'):
            r=json.loads(l);k=[x for x in('ids','gen_ids','tokens','gen') if x in r];g=r[k[0]] if k else None
            if g is None: print(list(r));sys.exit()
            m=sp[r['rid']];p=len(m['prompt_ids']);g=g[p:] if g[:p]==m['prompt_ids'] else g;e1=[n for n,e in m['meta']['tab'] if n>p];P[a][m['group'],s]=(g.index(TE) if TE in g else -1,len(g),(e1[0] if e1 else 10**9)-p,m['group'])
def key(a,j,s): return P[a].get((j,s)) or P[a].get((j.replace('fm','').replace('z',''),s))
v=lambda a,js:np.array([sum(bool(S[a][j+s]['right']) for s in('#1','#2'))*50. for j in js])
print('arm: right all | maths | puzzles || full memory %')
for a in arms: print(f'{a:4s}',' | '.join('%.1f'%v(a,js).mean() for js in T.values()),'||',' '.join('%.1f'%(100*np.mean([S[a][j+s]['full']>0 for j in js for s in('#1','#2')])) for js in T.values()))
for a,b in (('X','XP'),('X','XQ'),('XN','X'),('XF3','X'),('XG','XN'),('XF3','XG')):
    if a in S and b in S:
        o=[]
        for js in T.values(): d=v(a,js)-v(b,js);q=d[R.integers(0,len(d),(10000,len(d)))].mean(1);o.append('%+.1f [%.1f, %.1f]'%(d.mean(),*np.percentile(q,[2.5,97.5])))
        print(f'{a} - {b}: '+' | '.join(o))
print('closing of the thinking: arm, task, closed, of them before the first cut after the prompt, median token of closing (closed only), cut after closing')
for a in arms:
    G={}
    for (g,s),x in P[a].items(): G.setdefault('maths' if 'm3' in g else 'puzzles',[]).append(x)
    for t,x in sorted(G.items()): c=[y for y in x if y[0]>=0];print(f'{a:4s} {t} {len(c)} of {len(x)}, before first cut {sum(y[0]<=y[2] for y in c)}, median {np.median([y[0] for y in c]):.0f}, median first cut {np.median([y[2] for y in x]):.0f}')
