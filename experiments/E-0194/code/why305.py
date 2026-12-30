"""why305.py (host): step 305 a, where do X and the fill arms part? Share of texts ended by token t (new tokens), all arms, N8; before the first cut (about 5,600 tokens at .50, 7,100 at .60) only the write rule differs (8 bit, each / once in 9). Also: late text looping (distinct 8-grams of the last 1,000 tokens), agreement of the two tasks. Post hoc, for the cause, no verdict"""
import json,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';S=D+'E-0191/specs/';O=D+'E-0194/b/'
def arm(r,a):
    o={}
    for k in '01':
        X={x['rid']:x for x in json.load(open(f'{S}q179b{r}{a}{k}.json'))['rows']}
        for l in open(f'{O}q179b{r}{a}{k}.jsonl'):
            q=json.loads(l);x=X[q['rid']];g=q['gen'];t=g[-1000:];o[x['group'],x['rid'][-1]]=(x['meta']['task'],len(g),q['stopped'],len({tuple(t[i:i+8]) for i in range(len(t)-8)})/max(1,len(t)-8),min([n for n,e in x['meta']['tab']],default=0)-len(x['prompt_ids']))
    return o
A={(r,a):arm(r,a) for r,a in(('50','X'),('50','FX'),('50','PX'),('60','X'),('60','PX'))};T=(2048,4096,5120,6144,7168,8192,10240,12287)
for task in('math','zebra'):
    print(task,'ended by',T)
    for k,o in A.items():
        v=[q for q in o.values() if q[0]==task];print(' ',k,len(v),[round(100*np.mean([q[2] and q[1]<=t for q in v]),1) for t in T],'first cut (new tokens) median',int(np.median([q[4] for q in v])),'unended with a looping tail',sum(not q[2] and q[3]<.5 for q in v),'of',sum(not q[2] for q in v))
rng=np.random.default_rng(0)
for task in('math','zebra',None):
    K=[k for k in A['50','X'] if task is None or A['50','X'][k][0]==task];I=sorted({k[0] for k in K});f=lambda t:np.array([np.mean([np.mean([A[c][i,s][2] and A[c][i,s][1]<=t for c in(('50','PX'),('50','FX'),('60','PX'))])-np.mean([A[c][i,s][2] and A[c][i,s][1]<=t for c in(('50','X'),('60','X'))]) for s in '12']) for i in I])
    for t in(4096,5632,7168): d=f(t);b=[d[rng.integers(0,len(d),len(d))].mean() for _ in range(4000)];print(task,'fill - each, ended by',t,f'{100*d.mean():+.1f} [{100*np.percentile(b,2.5):.1f}, {100*np.percentile(b,97.5):.1f}]')
