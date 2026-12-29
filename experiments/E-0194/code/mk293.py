"""mk293.py [PRICES.npz] [run] (host; without run nothing is written; without prices: X, N, R): STEP 293, specs. N4 .50, 40 texts of step 285 (no price text), given tokens, real gradual queue. Every arm = X's own queue to a_mid (half of the state's freeable bytes, new token 2,260 at prompt 300), then ITS order under the SAME cap:
 X  X's prices | G  retaken at a_mid: signed first order of KL to the teacher + max(I, S^2) / 2 | D  the second part alone | F  |first order| alone (ScaleBITS's form: rival owed by k89) | W  G's prices shuffled over units inside a memory and width | N  no further cut (over the cap on purpose)
Read (read293.py) from a_mid to X's three-quarter point (about token 4,052), the reference's own cut and the common end. FROZEN in log.md 12-30 06:00; the cell was N8 there: N4 instead, written before any price exists, because all 40 texts cover its block (N8's block ends past most texts) and the state plan is the same in 97 % of heads"""
import sys,json,os,numpy as np
A_=sys.argv[1:];sys.argv=[sys.argv[0],'d'];import plan293 as Z
S=Z.S;W=S.W;B=S.B;CL,R_='N4',.5;SP='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/q179c50V_'
def load(f):
    z=np.load(f);g=lambda k:z[k];assert (z['plan_s']==PS).all() and (z['plan_k']==PK).all();o={}
    for u in('st','kv'):
        a=g(f'{u}_kl_S1');n=np.isfinite(a).any((2,3));k=a[n].mean(0)/2048;d=np.maximum(g(f'{u}_dr_I')[n].mean(0),(g(f'{u}_dr_S1')[n]**2).mean(0))/2/2048;o[u]=(k,d)
    return o
q=np.load('../plan293.npz');PS,PK=q['s'],q['k']
def go(M,p,T,st,kv,n0,s,k):
    """the queue of sched179.solve from the plan (s, k) at token n0 on; st [768, 5], kv [64, 2: to 3, to 2] = damage a token beyond the plan's own; any lower width in one step for both memories"""
    s,k=s.copy(),k.copy();iw={w:i for i,w in enumerate(W)};E=[];KB=lambda b,w:4096.*(w-2)*b;b2=S.B2;by=lambda b:sum(B[iw[int(w)]] for w in s)+96+S.WIN+b*b2+sum(KB(b,w) for w in k)
    for n in S.grid(p,p+T):
        if n<=n0: continue
        b=n//128
        while by(b)>M:
            best=(np.inf,)
            for i in range(768):
                a=iw[int(s[i])];c=st[i,a] if s[i]<PS[i] else 0.
                for j in range(a): best=min(best,((st[i,j]-c)/(B[a]-B[j]),0,i,W[j]))
            for i in range(64):
                c=kv[i,3-k[i]] if k[i]<PK[i] else 0.
                for w in range(2,k[i]): best=min(best,((kv[i,3-w]-c)/(4096.*(k[i]-w)*b),1,i,w))
            if len(best)==1: return [e for e in E if e[0]<n],n-1
            (k if best[1] else s)[best[2]]=best[3];E.append((n,'k' if best[1] else 's',best[2],best[3]))
    return E,p+T
def xprices():
    iw={w:i for i,w in enumerate(W)};a=np.array([Z.st[i,iw[int(PS[i])]] for i in range(768)]);s=Z.st-a[:,None];k=np.zeros((64,2));k[:,0]=Z.kv[:,0];k[:,1]=np.where(PK==4,Z.kv.sum(1),Z.kv[:,1]);return s,k
def shuf(st,kv):
    g=np.random.default_rng(293);s,k=st.copy(),kv.copy()
    for w in set(PS): i=np.flatnonzero(PS==w);s[i]=st[g.permutation(i)]
    for w in set(PK): i=np.flatnonzero(PK==w);k[i]=kv[g.permutation(i)]
    return s,k
def arms(f):
    o=dict(X=xprices())
    if f: P=load(f);o['G']=tuple(P[u][0]+P[u][1] for u in('st','kv'));o['D']=tuple(P[u][1] for u in('st','kv'));o['F']=tuple(np.abs(P[u][0]) for u in('st','kv'));o['W']=shuf(*o['G'])
    return o
def tables(p,L,A):
    """{arm: (events, last token)} for a prompt of p; the base is X's own real queue to its half point, so it is the plan of the prices only up to the prompt's block: asserted close"""
    M=S.cap(R_,CL,p);T=S.LIM[CL];n0,s,k=Z.at(CL,R_,p,.5);E0=[e for e in S.solve('Q',M,p,T,Z.st,Z.kv,Z.m,0)[0] if e[0]<=p+n0];same=((s==PS).mean(),(k==PK).mean());assert min(same)>.6,same;o={}
    for a,(st,kv) in A.items(): E,e=go(M,p,T,st,kv,p+n0,PS,PK) if False else go2(M,p,T,st,kv,p+n0,s,k);o[a]=(E0+E,e)
    o['N']=(E0,p+T);return o,n0
def go2(M,p,T,st,kv,n0,s,k):
    """a unit that X holds elsewhere than the priced plan at this prompt: its price is taken from where it stands (difference of prices, 0 above the plan)"""
    global PS,PK
    a,b=PS,PK;st2=np.nan_to_num(st,nan=0.);kv2=np.nan_to_num(kv,nan=0.)
    iw={w:i for i,w in enumerate(W)};st3=st2-np.array([st2[i,iw[int(s[i])]] for i in range(768)])[:,None];kv3=kv2-np.array([kv2[i,3-k[i]] if k[i]<4 else 0. for i in range(64)])[:,None];PS,PK=s,k
    try: return go(M,p,T,st3,kv3,n0,s,k)
    finally: PS,PK=a,b
def tab(E,last):
    D={}
    for n,q,i,w in E:
        if n<=last: D.setdefault(n,dict(s={},k={}))[q][int(i)]=int(w)
    o={}
    for n,d in D.items():
        o[n]={}
        if d['s']: o[n]['w']=[[w,128,sorted(i for i,u in d['s'].items() if u==w)] for w in sorted(set(d['s'].values()),reverse=True)]
        if d['k']: o[n]['l']=[['KV'[u//32],u%32//4,u%4,w] for u,w in sorted(d['k'].items())]
    return o
if __name__=='__main__':
    f=A_[0] if A_ and A_[0] not in('d','run') else None;dry='run' not in A_;A=arms(f);TG='g' if f else 'n';TX={}
    for b in range(1,9):
        J=json.load(open(SP+f'h285_p{b}.json'))
        for y in J['rows']:
            if y['meta']['ref']: TX[y['group']]=y
    h={a:b for a,b in J.items() if a not in('rows','mf')};g=sorted(TX,key=lambda z:-TX[z]['n_end']);assert len(g)==40;info={}
    if len(A)>1:      # frozen: dead if 90 % of the freed bytes are the same units
        o,n0=tables(300,0,A);n1=Z.at(CL,R_,300,.75)[0];Q={}
        for a,(E,e) in o.items():
            d={}
            for n,q,i,w in E:
                if 300+n0<n<=300+n1: d[q,int(i)]=int(w)
            Q[a]=d
        def fr(d): return {u:(B[W.index(int(PS[u[1]]))]-B[W.index(w)] if u[0]=='s' else 4096.*(PK[u[1]]-w)*(300+n1)//128) for u,w in d.items()}
        for a in Q: x,y=fr(Q['X']),fr(Q[a]);print(a,'units moved',len(y),'state bytes',int(sum(v for u,v in y.items() if u[0]=='s')),'KV bytes',int(sum(v for u,v in y.items() if u[0]=='k')),'share of X\'s bytes freed in the same units',round(sum(min(v,y.get(u,0)) for u,v in x.items())/sum(x.values()),3))
    for b in range(8):
        O=[]
        for n,z in enumerate(g[b::8]):
            y=TX[z];p=len(y['prompt_ids']);n1=Z.at(CL,R_,p,.75)[0];end=min(y['n_end'],(n1//128+5)*128);T,n0=tables(p,end,A);last=(p+end-1)//128*128
            for a,(E,e) in ([('R',([],p+end))]+[q_ for q_ in T.items() if not f or q_[0] not in 'XN']):      # X, N, R: first run (tag n), no price needed
                t=tab(E,last)
                if not any('l' in v for v in t.values()): t.setdefault(last,{})['l']=[['K',0,0,3]]
                rid=f'{z}_293{a}#1';info[rid]=[int(min(e-p,end)),int(n0),int(n1)];O.append(dict(y,rid=rid,hist=y['hist'][:end],t_b=end,n_end=end,meta=dict(y['meta'],tab=[[k,t[k]] for k in sorted(t)],last=p+end,arm='s293'+a,by='step 293',by285='ledger',ref=int(a=='R'),len0=end+n/1000)))
        print('h285_%s%d'%(TG,b+1),len(O),[(r['n_end'],info[r['rid']]) for r in O[:2]],flush=True)
        if not dry: json.dump(dict(h,by='ledger',mf=len(O),rows=O),open(SP+f'h285_{TG}{b+1}.json','x'))
    if not dry: json.dump(info,open(f'../info293{TG}.json','x'))
