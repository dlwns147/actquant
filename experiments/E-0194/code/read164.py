"""read164.py [--dir B] | test DIR (host, numpy only): the replay of sl164.py (f158L_00..05): 16 withheld texts, caps A and B, whole schedules on fixed texts. FROZEN 12-27 before any f158L output (the forecast ratios are in frozen164.txt)
 DAMAGE of a text and schedule = sum S(u) KL(R || schedule) / sum S(u) over its written tokens u (as read157, read158); of a schedule = mean over the 16 texts; a RATIO = ratio of these means; 95 % interval = 10,000 draws of the texts, paired
 THE READING, at cap A (primary) and at cap B (beside it, told with the 97.5 % interval because two caps are read), for SEARCH / SL* and for SEARCH / JK:
   interval below 1                 SEARCH / SL*: INTERLEAVING PAYS on fixed texts (it beats state last with every other freedom)        SEARCH / JK: THE SEARCH BEATS THE HAND ORDER
   interval above 1                 the other one is better: said so
   interval holds 1                 NOT SHOWN: no claim that the state has to go down among the KV cuts; state last is the simpler schedule and stands
   This is damage at a fixed text, not accuracy: step 159 decides about accuracy
 FORECAST AGAINST MEASURED, every pair of the six schedules: the plain sum of prices (which charges two lowerings together about 1 / .70 of what they do) against the measured ratio. Told: pairs whose measured ratio lies on the forecast side of 1; those whose interval leaves out 1 on the wrong side; pairs whose interval holds the forecast ratio; slope of log measured on log forecast through 0 (1 = right size)
 SEARCH / NOHORIZON: the price against the simpler ranking, which the exchange test could not tell apart. Told by the same words, no verdict
 Limits: 16 texts, withheld from the prices but of the same source; the search was chosen on the same model of damage that made SL*"""
import os,sys,glob,json,itertools,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE)
import forks158 as F,price159 as PR
ARM=('SEARCH','SL*','JLg','JK','GREEDY','NOHORIZON')
def load(R,B):
    S=PR.surv(H=8192,scale=12288);o={};f0={};files=sorted(glob.glob(os.path.join(R,'f158L_*.json')));assert len(files)==6,files
    for s in files:
        q=os.path.join(B,os.path.basename(s)[:-5]+'.jsonl.r157.npz');X=json.load(open(s))['rows']
        if not os.path.exists(q): raise SystemExit(f'not complete, nothing is read: {q}')
        z=np.load(q);assert z['rids'].tolist()==[x['rid'] for x in X]
        for i,x in enumerate(X):
            p,n=len(x['prompt_ids']),x['n_end'];k=z['kl'][i,p-1:p-1+n].astype(float);w=S[:n];assert np.isfinite(k).all()
            if x['meta']['arm']=='R': assert not k.any();continue
            a,c=x['meta']['arm'].split('.')
            for D,v in((o,(k*w).sum()/w.sum()),(f0,x['meta']['forecast'])): D.setdefault(c,{}).setdefault(x['group'],{})[a]=v
    return o,f0
def read(R,B,nb=10000):
    o,f0=load(R,B);res={};ix=np.random.default_rng(164).integers(0,16,(nb,16))
    for c in'AB':
        assert len(o[c])==16 and all(set(v)==set(ARM) for v in o[c].values());X,Y=(np.array([[D[c][g][a] for a in ARM] for g in o[c]]) for D in(o,f0));m,fc=X.mean(0),Y.mean(0);b=X[ix].mean(1);J={a:i for i,a in enumerate(ARM)}
        print(f"\nCAP {c}{' (primary)' if c=='A' else ' (from the prices alone)'}, 16 withheld texts; damage x 1,000: "+'  '.join(f'{a} {1e3*v:.3f} [{1e3*l:.3f}, {1e3*u:.3f}]' for a,v,l,u in zip(ARM,m,*np.percentile(b,(2.5,97.5),axis=0))));P=[]
        for x,y in itertools.combinations(ARM,2):
            i,j=J[x],J[y];q=b[:,i]/b[:,j];l,u,l2,u2=np.percentile(q,(2.5,97.5,1.25,98.75));r,f=m[i]/m[j],fc[i]/fc[j];P.append((r,l,u,f));res[c,x,y]=(r,l,u,f);print(f'  {x:9} / {y:9} measured {r:.3f} [{l:.3f}, {u:.3f}]  forecast {f:.3f}  lower in {int((X[:,i]<X[:,j]).sum())} of 16 texts'+(f'  97.5 % [{l2:.3f}, {u2:.3f}]' if x=='SEARCH' and y in('SL*','JK') else ''))
        r,l,u,f=np.array(P).T;k=np.abs(np.log(f))>1e-3;print(f'  forecast against measured, {int(k.sum())} pairs that the forecast tells apart: on the forecast side of 1 {int(((r<1)==(f<1))[k].sum())}, clearly on the wrong side {int((np.where(f<1,l>1,u<1))[k].sum())}, interval holds the forecast ratio {int(((l<=f)&(f<=u))[k].sum())}; slope of log measured on log forecast {(np.log(r)@np.log(f))/max(np.log(f)@np.log(f),1e-30):.2f}')
        for y,win,lose in(('SL*','INTERLEAVING PAYS on fixed texts','STATE LAST (SL*) IS BETTER'),('JK','THE SEARCH BEATS THE HAND ORDER','THE HAND ORDER IS BETTER'),('NOHORIZON','(told) the price beats the ranking without horizon','(told) the ranking without horizon is better')):
            r,l,u,f=res[c,'SEARCH',y];w=win if u<1 else lose if l>1 else 'NOT SHOWN';res[c,y]=w;print(f'  FROZEN READING, cap {c}, SEARCH / {y}: {r:.3f} [{l:.3f}, {u:.3f}]: {w}')
    return res
def test(D):
    """tables in DIR (sl164.py spec --out DIR), records made from the prices alone with a factor a text: measured ratios = forecast ones up to the tokens past the text's end"""
    import sched158 as S
    P=PR.prices(np.load(PR.OUT));g=glob.glob
    class G:      # sched158.fake looks for f158s_*
        glob=staticmethod(lambda q:g(q.replace('f158s_','f158L_')))
    keep=sys.modules['glob'];sys.modules['glob']=G
    try: S.fake(D,P)
    finally: sys.modules['glob']=keep
    r=read(D,D);e=[abs(np.log(v[0]/v[3])) for k,v in r.items() if len(k)==3];print('largest |log measured / forecast|',round(max(e),3));assert max(e)<.12;print('read164 TEST PASS')
if __name__=='__main__':
    v=sys.argv[1:]
    if v[:1]==['test']: test(v[1])
    else: read(F.R,v[v.index('--dir')+1] if '--dir' in v else PR.D+'b/')
