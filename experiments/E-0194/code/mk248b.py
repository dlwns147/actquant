"""mk248b.py (host) CELL..: step 248, the ANSWER half of the rule without labels. Texts = arm XC's own (573 heads at 2 bit from token 0) whose thinking closed; at n1 = first multiple of 128 after </think>: X's queue is solved again from the TOP (state 8 bit, KV as it stands) for the bytes at t_h = min(limit, n1 + L), L = 1,152 (95 % point of the answer lengths in arm X's texts at N8 .60, 1,121, to whole blocks; lengths only, no grading); the state takes those widths at n1 (up or down), KV cuts of that plan wait until memory is full; a head that has left 8 bit comes back to 6 at most (the engine's 8-bit store cannot be entered again; step 245: 6 bit for every head gives 90.8, as much as was to win); after n1 X's queue goes on as always from the new widths. No head list, no width, set by hand
Reading: frozen in mk248.py. Specs q179c50V_z<cell>{0,1}; new sampling seed as in step 246 (+7919*4). Texts that never close keep XC's result"""
import json,os,sys,numpy as np,sched179 as S
from verify245 import walk
from verify179 import grid
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';SP=D+'E-0191/specs/';TE=248069;B6,B4_,B3,B2_=(float(S.B[S.W.index(w)]) for w in(6,4,3,2));W0=sorted(int(h) for h in np.load(D+'E-0194/sets220.npz')['slow162'])
def hull6(c,ok):      # S.hull from 6 bit down
    o=[];i=3
    while 1:
        a=[j for j in range(i) if ok[j]]
        if not a: return o
        r=[(c[j]-c[i])/(S.B[i]-S.B[j]) for j in a];j=a[int(np.argmin(r))];o.append((i,j));i=j
HERE=os.path.dirname(os.path.abspath(__file__));x,_=S.load(S.O+'p179h_k1');st,kv=S.prices(x,np.arange(32));m=S.menu(HERE+'/cells_all.npz',[]);assert m[W0][:,[S.W.index(w) for w in(2,3,4,6)]].all()
HH=[S.hull(st[i],m[i]) for i in range(768)];assert m[:,3].all();h6=[hull6(st[i],m[i]) for i in range(768)];DV=kv.T.ravel()
L=1152
def solve(M,p,T,n1,C):
    q=np.zeros(768,int);r=np.full(768,np.inf);f=np.zeros(768)
    def upd(i):
        r[i]=np.inf
        if q[i]<len(H[i]): a,b=H[i][q[i]];f[i]=S.B[a]-S.B[b];r[i]=(st[i,b]-st[i,a])/f[i]
    top=[8]*768;wid=lambda i:top[i] if q[i]==0 else S.W[H[i][q[i]-1][1]]
    H=list(HH)
    for i in C: q[i]=len(H[i])
    for i in range(768): upd(i)
    cut=np.zeros(128,bool);s=float(S.UB)-len(C)*(S.B[4]-S.B[0]);E=[(p,'s',i,2) for i in C];st_n1=None
    def step(b,s,cut,rec):      # one step of X's queue; None = nothing left
        a=~cut;a[64:]&=cut[:64];y=np.where(a,DV/(S.SV*b),np.inf) if b else np.full(128,np.inf);j=int(y.argmin());i=int(r.argmin())
        if y[j]==np.inf and r[i]==np.inf: return None
        if r[i]<=y[j]:
            rec('s',i,S.W[H[i][q[i]][1]]);d=f[i];q[i]+=1;upd(i);return s-d
        cut[j]=1;rec('k',j%64,3-j//64);return s
    for n in grid(p,p+T):
        b=n//128
        if n==n1:
            old=[wid(i) for i in range(768)];q[:]=0
            for i in range(768):
                if old[i]<8: top[i]=6;H[i]=h6[i]
                upd(i)
            s=float(S.UB)-sum(S.B[4]-S.B[3] for i in range(768) if top[i]==6);c2=cut.copy();bh=min(p+T,n1+L)//128
            while s+S.WIN+bh*(S.B4-(S.SV*c2).sum())>M:
                z=step(bh,s,c2,lambda *_:None)
                if z is None: break
                s=z
            new=[wid(i) for i in range(768)];E+=[(n,'s',i,new[i]) for i in range(768) if new[i]!=old[i]];UPS.append((old,new))
        while s+S.WIN+b*(S.B4-(S.SV*cut).sum())>M:
            z=step(b,s,cut,lambda k,i,w:E.append((n,k,i,w)))
            if z is None: return [e for e in E if e[0]<n],n-1
            s=z
    return E,p+T
def tab(E):
    T={}
    for k,v in S.table(sorted(E,key=lambda e:e[0]),'Q'): T[k]={**({'v':[[w,8,g] for w,g in v['m']]} if 'm' in v else {}),**({'l':v['l']} if 'l' in v else {})}
    return [[k,T[k]] for k in sorted(T)]
h0={k:v for k,v in json.load(open(SP+'q179c50V_hW1.json')).items() if k not in('rows','mf')}
if __name__=='__main__':
  C=np.load(D+'E-0194/set248.npy').tolist();assert len(C)==573
  for c in sys.argv[1:]:
    T=S.LIM[{'a':'N4','b':'N8','c':'N16'}[c[0]]];assert c[0]=='b','L is measured at N8'
    for z in '01':
        E0={r['rid']:r for r in json.load(open(SP+f'q179{c}XC{z}.json'))['rows']};R=[];st_=[]
        for l in open(D+f'E-0194/b/q179{c}XC{z}.jsonl'):
            y=json.loads(l);e=E0[y['rid']]
            if TE not in y['gen']: continue
            g=y['gen'][:y['gen'].index(TE)+1];p=len(e['prompt_ids']);k=len(g);n1=-(-(p+k+1)//128)*128
            if k>=T-1 or n1>=p+T: continue
            UPS=[];M=e['meta']['M'];EE,end=solve(M,p,T,n1,C);t=tab(EE);old=[[a,{**({'v':[[w,8,q] for w,q in v['m']]} if 'm' in v else {}),**({'l':v['l']} if 'l' in v else {})}] for a,v in e['meta']['tab']]
            assert [q for q in t if q[0]<n1]==[q for q in old if q[0]<n1],'the text before </think> had another table'
            w=walk(t,h0['k0'],p,p+T,M,all_=False,every=False);w0=walk(old,h0['k0'],p,p+T,M,all_=False,every=False);assert max(w)>=max(w0),('ends earlier',max(w),max(w0));assert max(v[0] for v in w.values())<=M
            if UPS: a,b=map(np.array,UPS[0]);st_.append((a.mean(),b.mean(),(b>a).sum(),(b<a).sum(),(b[W0]==2).sum(),max(w)-p-k))
            R.append(dict(e,rid=f"{e['group']}_248{c}XCR#{int(z)+1}",hist=g,t_b=k,seed=e['seed']+7919*4,meta=dict(e['meta'],tab=t,arm='s248'+c,by='step 248')))
        R.sort(key=lambda r:-len(r['hist']));n=f'q179c50V_z{c}{z}';json.dump(dict(h0,mf=25,rows=R),open(SP+n+'.json','w'));print(n,len(R),'texts of',len(E0),'| medians: mean state width before, after, heads up, down, of the 162 still at 2 bit, tokens the answer may take:',np.median(np.array(st_),0).round(2).tolist(),flush=True)
