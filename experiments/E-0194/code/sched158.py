"""sched158.py (host: numpy, scipy): step 157b amended (12-27 17:29): the searched schedule beside gradual state last and the other orders by MEASURED damage of whole schedules on the fixed texts, through joint158.py (run158.sh f158s_00 ..). Reader: read158.py
  spec [--price F] [--bytime] [--tl S]     (64 integer programs of up to S = 60 s, one a core: cpu_job.sh -c 8, about 8 min) needs the real prices (price159.py fit). Writes f158s_00..03 (16 withheld texts, both caps, 4 texts x 13 rows) and f158s_04, 05 (16 fit texts, cap A only, 8 texts x 7 rows), and sched158.json (caps, forecasts)
  test DIR                                 the same on synthetic prices into DIR, fake runs from known additive damage, then read158
ROWS of a text and cap, all under the same limit at every token: SEARCH = integer program | GREEDY = online rule | JLg = gradual state last: KV to 3, KV to 2, then the groups one by one, cheapest C / byte first (an ABLATION since the amendment of 18:02: one point of our own search space, no gate) | JL = the same, all heads at once | JK | RANDOM = random unit each time, seed = text; it lowers
 whenever SEARCH has freed more, so its bytes follow SEARCH's to within one unit (blocks and groups have other sizes: exact equality is not possible; the difference is printed). R once a text
JLp (forecast always printed; rows only with --kvorder, one more a text and cap) = gradual state last whose KV blocks also go by price, not oldest first. SEARCH differs from JLg in TWO things, which KV block goes and when the state goes; SEARCH / JLp is the second alone (in the test world where the state is dear, SEARCH still beats JLg, by the block order only)
CAPS  A = N8's own scaled cap of step 157a, mk140.cap(prompt, 8,192). B = the looser cap (+5, +15, +30 %) with the largest forecast gain 1 - SEARCH / JLg, chosen from the prices on the FIT texts' prompts alone, among those where JLg still has at least a fifth of its damage at cap A (a gain on nothing is no gain)
The search weighs tokens by S up to prompt + 8,192 written tokens; the texts end at 8,192 cached. Entries beyond that are cut off"""
import os,sys,json,zlib
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import multiprocessing as mp,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE)
import forks158 as F,price159 as PR,solve158 as Q
MK,L=F.MK,F.L;ARM=('SEARCH','GREEDY','JLg','JL','JK','RANDOM');SLACK=(.05,.15,.3)
def plans(P,p,M,seed,bytime,tl):
    A=PR.Price(P,p,PR.surv(H=8192,scale=12288),bytime);c=Q.Case(A,p,L,M);x,i=Q.exact(c,tl);g=np.argsort(c.cs[:,0]/c.B)
    o=dict(SEARCH=x,GREEDY=Q.greedy(c),JLg=Q.queue(c,Q.ranked([4,3,'g'],g)),JLp=Q.kvprice(c,g),JL=Q.queue(c,Q.ranked([4,3,'all'])),JK=Q.queue(c,Q.ranked([4,'all',3])),RANDOM=Q.rand(c,seed,c.freed(x)-Q.D2));return c,o,i
def _one(a): return plans(*a)
def many(J):
    """one integer program a core; order kept"""
    n=min(len(os.sched_getaffinity(0)),len(J),16)
    with mp.get_context('fork').Pool(n) as q: return q.map(_one,J,chunksize=1)
def choose(P,X,bytime,tl):
    V={}
    J=[(P,p,int(MK.M.cap(p,L)*(1+s)),0,bytime,tl) for s in(0.,*SLACK) for p in(len(x['prompt_ids']) for x in X)];R=many(J)
    for i,s in enumerate((0.,*SLACK)): V[s]=np.mean([[c.cost(o[a]) for a in('SEARCH','JLg')] for c,o,_ in R[i*len(X):(i+1)*len(X)]],0)
    print('forecast on fit prompts, nats a text, slack: SEARCH, JLg, gain:',{s:(round(a,3),round(b,3),f'{100*(1-a/b):.1f} %') for s,(a,b) in V.items()});k=[s for s in SLACK if V[s][1]>=.2*V[0.][1]] or [SLACK[0]];return max(k,key=lambda s:1-V[s][0]/V[s][1]),{str(s):v.tolist() for s,v in V.items()}
def spec(P,put,out,bytime=False,tl=60,kvorder=False):
    arms=ARM+('JLp',)
    U=F.units();Z=F.design();T={r:[z[0] for z in Z if z[1]==r] for r in('test','fit')};fx=sorted(T['fit'],key=lambda x:len(x['prompt_ids']));B,V=choose(P,fx[2::5],bytime,tl);print('cap B: slack',B);W=PR.surv(H=8192,scale=12288);M8=Q.mk8();J=[(x,s) for x in T['test'] for s in(0.,B)]+[(x,0.) for x in T['fit']];K=many([(P,len(x['prompt_ids']),int(MK.M.cap(len(x['prompt_ids']),L)*(1+s)),zlib.crc32(x['group'].encode()),bytime,tl) for x,s in J]);K={(x['group'],s):v for (x,s),v in zip(J,K)};FC={};by={};dif={};gaps=[]
    def rows(x,S):
        p=len(x['prompt_ids']);r=[MK.row(x,'R',L,F.FAR)];r[0]['meta']['role']=role
        for nm,s in S:
            m=int(MK.M.cap(p,L)*(1+s));c,o,i=K[x['group'],s];gaps.append(i['gap']);bs={}
            for a in arms:
                Q.verify(c,o[a],U,M8);t=[e for e in c.table(o[a],U) if e[0]<=L];y=MK.row(x,'R',L,F.FAR,'Tab',a+'.'+nm);b,_=F.ledger(t,p,L,U);assert b.max()<=m;w=W[1:len(b)+1];bs[a]=b;y['meta'].update(M=m,tab=F.to158(t,p,L),role=role,cap=nm,slack=s,forecast=float(c.cost(o[a])/W.sum()))
                if a!='JLp' or kvorder: r.append(y)
                FC.setdefault((nm,a),[]).append(y['meta']['forecast']);by.setdefault((nm,a),[]).append((b*w).sum()/w.sum())
            dif.setdefault(nm,[]).append((np.abs(bs['RANDOM']-bs['SEARCH']).max(),(bs['RANDOM']-bs['SEARCH']).mean()))
        return r
    n=0
    for role,S,k in(('test',(('A',0.),('B',B)),4),('fit',(('A',0.),),8)):
        X=sorted(T[role],key=lambda x:len(x['prompt_ids']))
        for i in range(0,16,k): put(f'f158s_{n:02d}',[y for x in X[i:i+k] for y in rows(x,S)]);n+=1
    print('forecast damage x 1,000 a token (plain sum of prices) and mean MB in use, weighted by S:');[print(f'  cap {nm} {a:7} {1e3*np.mean(v):.3f}  {np.mean(by[nm,a])/1e6:.2f} MB') for (nm,a),v in FC.items()]
    print('RANDOM - SEARCH bytes: largest at any token, mean',{k:(int(max(v[0] for v in x)),int(np.mean([v[1] for v in x]))) for k,x in dif.items()},'; largest gap of the integer program',f'{max(gaps):.0e}')
    print(f'{n} specs; at 825 s a batch ({"60 or 64" if kvorder else "52 or 56"} rows, not timed at that size) {n*825/3600:.2f} GPU-h, the 16 withheld texts alone {4*825/3600:.2f}');json.dump(dict(B=B,choice=V,forecast={f'{a}.{nm}':v for (nm,a),v in FC.items()}),open(out,'w'))
def fake(D,P,bytime=False,seed=0):
    """r157 files whose KL = text factor x sum of the units' curves, from the tables alone"""
    import glob;U=F.units();f=np.log(.5);r=np.random.default_rng(seed);A={};G={F.X(g['heads'][0]):i for i,g in enumerate(U['groups'])}
    for s in sorted(glob.glob(D+'/f158s_*.json')):
        X=json.load(open(s))['rows'];n_=max(len(x['prompt_ids'])+x['n_end'] for x in X);kl=np.full((len(X),n_),np.nan)
        for i,x in enumerate(X):
            p=len(x['prompt_ids']);e=p-1+x['n_end'];kl[i,p-1:e]=0;h=A.setdefault(x['group'],np.exp(r.normal(0,.5)))
            if x['meta']['arm']=='R': continue
            q=PR.Price(P,p,PR.surv(H=8192,scale=12288),bytime);w=[4]*F.blk(p);ph=4;tb=dict(x['meta']['tab']);add=lambda n,d:kl[i].__setitem__(slice(n,e),kl[i,n:e]+h*(q.A[:e-n]@d))
            for n in [p]+F.grid(p,L):
                v=tb.get(n,{})
                if n>p:
                    ph=v.get('new',ph);w.append(ph)
                    if ph==3: add(n,q.kvd(n,n-128*len(w))[0])
                for b,to in v.get('k',[]):
                    while w[b]>to: add(n,q.kvd(n,n-128*(b+1))[4-w[b]]);w[b]-=1
                for g in v.get('s',[]):
                    for a in ([G[z] for z in g if z in G]): add(n,np.maximum(q.P['pool'],0)[a])
        np.savez(D+'/'+os.path.basename(s)[:-5]+'.jsonl.r157.npz',kl=kl,rids=np.array([x['rid'] for x in X]))
def test(D):
    import read158 as RD
    os.makedirs(D,exist_ok=True);P=Q.synthetic(0);put=lambda n,r:json.dump(dict(rows=r),open(f'{D}/{n}.json','w'));spec(P,put,D+'/sched.json',tl=20,kvorder=True);fake(D,P);o=RD.read(D,D)
    for c in'AB': r=o['test',c];assert r['SEARCH','JLg'][2]<1 and r['WIN'] and abs(r['forecast']['JLg']-r['forecast_measured']['JLg'])<.05,(c,r)      # measured ratios = forecast ones when damage adds up
    # a world where the state is dear: the search IS state last, no win may be told
    P2=dict(P,pool=P['pool']*60,st=P['st']*60);D2=D+'/dear';os.makedirs(D2,exist_ok=True);put=lambda n,r:json.dump(dict(rows=r),open(f'{D2}/{n}.json','w'));spec(P2,put,D2+'/sched.json',tl=20,kvorder=True);fake(D2,P2);z=RD.read(D2,D2)['test','A'];assert z['SEARCH','JLp'][0]>z['SEARCH','JLg'][0];print('sched158 / read158 TEST PASS')
if __name__=='__main__':
    v=sys.argv[1:];g=lambda k,d:v[v.index(k)+1] if k in v else d
    if v[0]=='test': test(v[1])
    else: spec(PR.prices(np.load(g('--price',PR.OUT))),MK.put,os.path.join(HERE,'sched158.json'),'--bytime' in v,float(g('--tl',60)),'--kvorder' in v)
