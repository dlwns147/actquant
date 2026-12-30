"""mk301.py [d] (host): STEP 301 (Claude, p149; user 12-30 13:5x: whole-model score): SPLIT queue = X's gradient price until HALF of what can be freed at the present length (state 8 -> 2 bit + KV 4 -> 2 bit) is freed, then the price learned from whole-plan KL: P = fit236 (step 236a), Q = fit240. Real gradual queues on the 40 unseen texts of step 243, N4 and N8 at .50, X beside them in the same batch.
FROZEN before output: read = KL summed over the last half of the span from X's first cut to the end; P or Q >= 10 % below X with the 95 % upper end below 1 at N4 or at N8, and its sum over the whole span not above X's: the order is NOT exhausted, the late whole-plan price goes on to answers. Else this form of the whole-model score ends. Lead's forecast: .97 to 1.03, fails (N was never below X in any quarter of step 243, late243.py). Two arms, two lengths: told as four looks"""
import json,sys,numpy as np,sched179 as S;D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';SP=D+'E-0191/specs/q179c50V_';DRY=len(sys.argv)>1;W=np.array(S.W);WL=W.tolist();LF=6000.
x,_=S.load(S.O+'p179h_k1');xs,xk=map(np.asarray,S.prices(x,np.arange(32)));Z=np.load('../fit240.npz');k=Z['kv'];N=(np.c_[Z['state'][:,::-1],np.zeros(768)],np.c_[k[:,0],np.maximum(k[:,1]-k[:,0],1e-9)])
R=np.stack([np.load(f'../long242_{t}.npz')['res'] for t in('c000T','c012T','c016T','c029T')]).astype(float);q=(R[:,:,:,0,:,0]/np.maximum(R[:,:,:,0,:,1],1e-30)).mean(0)[:,::-1];q=np.maximum.accumulate(q,2)   # head, width 2 3 4 6, window; the error does not fall with time but for sampling
ed=np.array([0,16,64,128,256,512,1024,1536.])
Y=np.load('../fit236.npz');N2=(np.c_[Y['state'][:,::-1],np.zeros(768)],np.diff(np.c_[np.zeros(64),Y['kv']],axis=1))
def F(rem): L=np.clip(rem-ed[:-1],0,np.diff(ed));L[-1]+=max(0,rem-1536);return (q*L).sum(2)
F0=F(LF)
SWT=[]
def solve(M,p,T,st,kv,rem,late=None):
    """sched179.solve('Q') with the first hull edge from the CURRENT width taken again at every full memory; rem None = constant prices"""
    B=np.array([S.B[i] for i in range(5)],float);cur=np.full(768,4);cut=np.zeros(128,bool);D0=np.asarray(kv).T.ravel();s=float(S.UB);E=[];ii=np.arange(768)
    for n in S.grid(p,p+T):
        b=n//128;c=np.array(st,float);d=D0
        if rem is not None: r=max(rem-n,1);c[:,:4]*=F(r)/F0;d=D0*r/LF
        while s+S.WIN+b*(S.B4-(S.SV*cut).sum())>M:
            if late is not None and (S.UB-s)+b*(S.SV*cut).sum()>=.5*(768*(B[4]-B[0])+b*S.SV.sum()): st,D0=late[0],np.asarray(late[1]).T.ravel();c=np.array(st,float);d=D0;late=None;SWT.append(n-p)
            a=~cut;a[64:]&=cut[:64];x_=np.where(a,d/(S.SV*b),np.inf) if b else np.full(128,np.inf);j=int(x_.argmin());fr=B[cur][:,None]-B[None];ra=np.where(fr>0,np.maximum(c-c[ii,cur][:,None],1e-30)/np.maximum(fr,1),np.inf);w=ra.argmin(1);y=ra[ii,w];i=int(y.argmin())
            if x_[j]==np.inf and y[i]==np.inf: return [e for e in E if e[0]<n],n-1
            if y[i]<=x_[j]: E.append((n,'s',i,WL[w[i]]));s-=B[cur[i]]-B[w[i]];cur[i]=w[i]
            else: cut[j]=1;E.append((n,'k',j%64,3-j//64))
    return E,p+T
import functools
@functools.lru_cache(None)
def plan(a,r,cl,p):
    T=S.LIM[cl];M=S.cap(r,cl,p)
    return solve(M,p,T,xs,xk,None,dict(X=None,P=N2,Q=N)[a])
    e=p+T
    for _ in range(4):
        E,g=solve(M,p,T,*N,e)
        if g==e: break
        e=g
    return E,g
if __name__=='__main__':
    p=1024;t=S.cap(.5,'N8',p);o=S.solve('Q',t,p,12288,xs,xk,np.ones((768,5),bool),0);m=solve(t,p,12288,xs,xk,None);print('own solver = sched179 for X:',o[1]==m[1],len(o[0]),len(m[0]),sorted(o[0])==sorted((a,b,c,int(d)) for a,b,c,d in m[0]))
    for cl in('N4','N8'):
        for r in(.5,):
            for a in 'XPQ':
                E,g=plan(a,r,cl,p);s=np.full(768,8);v=np.full(64,4);z=[]
                for n,k_,i,w in E: (s if k_=='s' else v)[i]=w
                n0=[n for n,k_,*_ in E if k_=='s'];print(cl,r,a,'reach',g-p,'first cut',E[0][0]-p if E else None,'median state step',int(np.median(n0))-p if n0 else None,'end',{int(w):int((s==w).sum()) for w in W},'KV %.2f'%v.mean())
    print('switch at token',SWT)
    if DRY: sys.exit()
    TX={}
    for b in range(1,9):
        for y in json.load(open(SP+f'r{b}.json'))['rows']:
            if y['meta']['ref']: TX[y['group']]=y
    g=sorted(TX,key=lambda z:-TX[z]['n_end']);assert len(g)==40;h0={a:b for a,b in json.load(open(SP+'r1.json')).items() if a not in('rows','mf')};info={}
    for b in range(8):
        O=[]
        for n,z in enumerate(g[b::8]):
            y=TX[z];p=len(y['prompt_ids']);L=y['n_end'];last=(p+L-1)//128*128
            for a in['R']+[f'{a}{cl}_{int(100*r)}' for cl in('N4','N8') for r in(.5,) for a in 'XPQ']:
                E={};e=p+L
                if a!='R':
                    ev,e=plan(a[0],int(a[-2:])/100,a[1:3],p);dd={}
                    for n_,k_,i,w in ev:
                        if n_<=min(last,p+S.LIM[a[1:3]]): dd.setdefault(n_,{'s':{},'k':{}})[k_][i]=int(w)
                    for n_,d in dd.items():
                        E[n_]={}
                        if d['s']: E[n_]['v']=[[w,8,sorted(int(i) for i,u in d['s'].items() if u==w)] for w in(6,4,3,2) if w in d['s'].values()]
                        if d['k']: E[n_]['l']=[['KV'[u//32],u%32//4,u%4,w] for u,w in sorted((int(u),w) for u,w in d['k'].items())]
                if not any('l' in e_ for e_ in E.values()): E.setdefault(last,{})['l']=[['K',0,0,3]]
                rid=f'{z}_301{a}#1';info[rid]=[int(min(e-p,L)),sorted(E)[0]-p];O.append(dict(y,rid=rid,meta=dict(y['meta'],tab=[[t_,E[t_]] for t_ in sorted(E)],last=p+L,arm='s301'+a,by='step 301',ref=int(a=='R'),len0=L+n/1000)))
        json.dump(dict(h0,mf=len(O),rows=O),open(SP+f'v{b+1}.json','x'));print('v%d'%(b+1),len(O),[r['n_end'] for r in O[::7]],flush=True)
    json.dump(info,open('../info301.json','w'))
