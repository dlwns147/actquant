"""split426.py CLASS(u|v) ARMS(Og,Op,..) (host; partner p209; written before any 16K output): on the items of step 426: natural right, forced right, draws that finish their forced answer, both finish, agreement; then agreement and right only where both draws of BOTH arms finish. First arm against each other, 95 %, items resampled.
Reading for 16K: a gain of Og - Op in agreement that is gone among items where all four finish = agreement follows completion again: parked as a score."""
import json,sys,numpy as np,mkfa320 as F
a=open('agree244.py').read();i=a.index('def box');ns={};exec('import json,re\n'+a[i:a.index('\nN={}',i)],ns);T=F.tok();c=sys.argv[1];ARMS=sys.argv[2].split(',')
S={q['id']:q['value']>0 for f in({'u':['score_426.json'],'v':['score_426v.json','score_426z.json']}[c]) for q in (json.load(open(F.B+f)) if __import__('os').path.exists(F.B+f) else [])};V={}
for x in ARMS:
    N=json.load(open(f'{F.B}results/side_q179{c}50{x}.json'))['rows']
    for s in '01':
        n=f'q179{c}50{x}{s}f';R={r['rid']:r for r in json.load(open(F.SP+n+'.json'))['rows']}
        for q in F.lines(F.B+n+'.jsonl'):
            r=R[q['rid']];m=r['meta'];V.setdefault((m['item'],m['task']),{})[x,s]=((ns['box'] if m['task']=='math' else ns['grid'])(T.decode(q['gen'][r['t_b']:])),bool(q['stopped']),S['|'.join([x,s,m['item'],m['task']])],float(N[r['group']+f'#{int(s)+1}']['right']))
I=sorted(i for i in V if len(V[i])==2*len(ARMS));g=np.random.default_rng(209)
M={x:np.array([[np.mean([V[i][x,s][3] for s in '01']),np.mean([V[i][x,s][2] for s in '01']),np.mean([V[i][x,s][1] for s in '01']),all(V[i][x,s][1] for s in '01'),V[i][x,'0'][0] is not None and V[i][x,'0'][0]==V[i][x,'1'][0]] for i in I],float)*100 for x in ARMS}
def say(D,names):
    b=D[g.integers(0,len(D),(10000,len(D)))].mean(1);return ' | '.join(f'{n} {D[:,k].mean():+.1f} [{np.percentile(b[:,k],2.5):.1f}, {np.percentile(b[:,k],97.5):.1f}]' for k,n in enumerate(names))
L=['natural right','forced right','finished','both finished','agree'];print(len(I),'items')
for x in ARMS: print(x,dict(zip(L,M[x].mean(0).round(1).tolist())))
for y in ARMS[1:]:
    print(ARMS[0],'-',y,':',say(M[ARMS[0]]-M[y],L));k=(M[ARMS[0]][:,3]>0)&(M[y][:,3]>0);print('   all four finish,',k.sum(),'items:',say((M[ARMS[0]]-M[y])[k][:,[1,4]],['forced right','agree']))
