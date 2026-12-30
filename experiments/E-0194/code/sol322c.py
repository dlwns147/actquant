"""sol322c.py (host) = sol322b.py + state cuts placed at the LAST FOLD BEFORE the bytes are needed (review 1231-0345 B1: a new width is stored only at the next ninth write, so sol322b let state bytes count up to 9 writes early), check() of the bytes really stored at every token, and an order for the state alone under another plan's state bytes
sol322b.py (host) = sol322.py's sizes and queue, with start widths, GGA's own allocation and the arms of step 322 c.
rates(NAMES, texts) state [L, H, 5], KV [A, 2, Hk, 3] damage a token (KV: a token and stored block), GGA cost [L, H, 5]
gga(g, c, mean)     GGA + PW widths: least summed cost with the bytes of a uniform state of `mean` codes a value (convex hull greedy)
plan(g, O, P, T, cap, ..) -> dict(state [[l, h, w]], kv [[a, r, h, w]], ev, reach): memory checked at token 0 and at every full block of 128; what is lowered at token 0 is a start width; reach = first token the lowest plan does not hold"""
import numpy as np,sol322 as S
from sol322 import geo,full,queue,SW,KW,D
def rates(names,texts=None):
    s,k,c=[],[],[]
    for n in names:
        z=np.load(D+f'E-0194/b/{n}.jsonl.price.npz');rid=[str(r) for r in z['rids']]
        for q in z.files:
            if q[:3]!='st_' or texts is not None and rid[int(q.split('_')[1])] not in texts: continue
            x=z[q].astype(float);y=z['kv_'+q[3:]].astype(float);P=int(z['P_'+q.split('_')[1]]);T=x.shape[-1]*9;nb=sum((P+128*i+64)//128 for i in range(y.shape[4]));s.append(.5*(x**2).sum(-1)/T);k.append(.5*(y.sum(4)**2).sum(-1)/nb/128);c.append(z['gg_'+q[3:]].astype(float)/T)
    return np.array(s),np.array(k),np.array(c)
def gga(g,c,mean,cap=None):
    W=np.full((g['L'],g['H']),8);B=g['sb'];cap=g['L']*g['H']*(B[2]+(mean-2)*g['N']*g['V']/8) if cap is None else cap;b=W.size*B[8]
    for _,_,u,w in queue(g,c,np.zeros((g['A'],2,g['Hk'],3))):
        if b<=cap: break
        if _=='s' and w<W[u]: b+=B[w]-B[int(W[u])];W[u]=w
    return W
def plan(g,O,P,T,cap,state=None,layers=False):
    L,H,A,Hk=g['L'],g['H'],g['A'],g['Hk'];sw=np.full((L,H),8) if state is None else state.copy();kw=np.full((A,2,Hk),4);O=[o for o in O if not(state is not None and o[1]=='s')];i=0;ev=[];early=[];sb=sum(g['sb'][int(w)] for w in sw.flat);kb=sum(g['kb'][4])*A*Hk;s0=k0=None;reach=T
    for t in range(T+1):
        if t and (P+t)%128: continue
        n=(P+t)//128
        if layers:
            sh=(cap-g['win']-sb)/A;w=next((w for w in KW if n*Hk*sum(g['kb'][w])<=sh),None)
            if w is None: reach=t;break
            if w!=kw[0,0,0]: ev+=[[t,'k',a,r,h,int(w)] for a in range(A) for r in(0,1) for h in range(Hk)] if t else [];kw[:]=w
        else:
            while sb+g['win']+n*kb>cap and i<len(O):
                _,c,u,w=O[i];i+=1
                if c=='s': sb+=g['sb'][w]-g['sb'][int(sw[u])];sw[u]=w
                else: kb+=g['kb'][w][u[1]]-g['kb'][int(kw[u])][u[1]];kw[u]=w
                te=t if c=='k' else t//9*9-1
                if te>=0 and t: ev.append([te,c,*map(int,u),int(w)])
                elif t: early.append((u,w))
            if sb+g['win']+n*kb>cap: reach=t;break
        if t==0: s0,k0=sw.copy(),kw.copy()
    if s0 is None: s0,k0=sw,kw
    for u,w in early: s0[u]=w
    return dict(state=[[l,h,int(s0[l,h])] for l in range(L) for h in range(H)],kv=[[a,r,h,int(k0[a,r,h])] for a in range(A) for r in(0,1) for h in range(Hk)],ev=ev,reach=reach,end=dict(s={int(w):int((sw==w).sum()) for w in SW},k={int(w):int((kw==w).sum()) for w in KW}))
def check(g,p,P,T,cap):
    """bytes stored at every step up to the plan's reach: a state width counts from the step after its fold, a KV width at once; -> largest excess over the cap (<= 0 = fits)"""
    sw={(l,h):w for l,h,w in p['state']};kw={(a,r,h):w for a,r,h,w in p['kv']};E={}
    for e in p['ev']: E.setdefault(e[0],[]).append(e)
    sb=sum(g['sb'][w] for w in sw.values());kb=sum(g['kb'][w][u[1]] for u,w in kw.items());m=-1e30;pend=[]
    for t in range(p['reach']):
        for e in E.get(t,[]):
            if e[1]=='k': u=tuple(e[2:5]);kb+=g['kb'][e[5]][u[1]]-g['kb'][kw[u]][u[1]];kw[u]=e[5]
            else: pend.append(e)
        m=max(m,sb+g['win']+(P+t)//128*kb-cap)
        if (t+1)%9==0:
            for e in pend: u=tuple(e[2:4]);sb+=g['sb'][e[4]]-g['sb'][sw[u]];sw[u]=e[4]
            pend=[]
    return m
def follow(g,O,p,start=8):
    """state cuts of p replaced by cuts from the list O (state steps only), each time until the state is no larger than p's; KV as in p"""
    O=[o for o in O if o[1]=='s'];i=0;sw=np.full((g['L'],g['H']),start);tb=lambda q:sum(g['sb'][w] for w in q.values());q={(l,h):w for l,h,w in p['state']};b=sw.size*g['sb'][start];E={};ev=[e for e in p['ev'] if e[1]=='k'];s0=None
    for e in p['ev']:
        if e[1]=='s': E.setdefault(e[0],[]).append(e)
    for t in [-1]+sorted(E):
        for e in E.get(t,[]): q[tuple(e[2:4])]=e[4]
        B=tb(q)
        while b>B and i<len(O):
            _,_,u,w=O[i];i+=1;b+=g['sb'][w]-g['sb'][int(sw[u])];sw[u]=w
            if t>=0: ev.append([t,'s',*map(int,u),int(w)])
        if t<0: s0=sw.copy()
    return dict(p,state=[[l,h,int(s0[l,h])] for l in range(g['L']) for h in range(g['H'])],ev=sorted(ev,key=lambda e:e[0]),end=dict(p['end'],s={int(w):int((sw==w).sum()) for w in SW}))
def shuffle(g,O,rng):
    ps=rng.permutation(g['L']*g['H']);pk=[rng.permutation(g['A']*g['Hk']) for _ in(0,1)];o=[]
    for q,c,u,w in O:
        if c=='s': u=divmod(int(ps[u[0]*g['H']+u[1]]),g['H'])
        else: a,h=divmod(int(pk[u[1]][u[0]*g['Hk']+u[2]]),g['Hk']);u=(a,u[1],h)
        o.append((q,c,u,w))
    return o
if __name__=='__main__':                       # test on made-up prices
    rng=np.random.default_rng(0)
    for d in('nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16','tiiuae/Falcon-H1-Tiny-R-0.6B','tiiuae/Falcon-H1-1.5B-Deep-Instruct'):
        g=geo(d);s=np.sort(rng.lognormal(-14,2,(g['L'],g['H'],5)),-1);k=np.sort(rng.lognormal(-16,2,(g['A'],2,g['Hk'],3)),-1);O=queue(g,s,k)
        for P,T in((300,4096),(1000,4096),(1000,5120)):
            cap=.5*full(g,P+T);r={'J':plan(g,O,P,T,cap),'shuf':plan(g,shuffle(g,O,rng),P,T,cap),'PM8':plan(g,O,P,T,cap,np.full((g['L'],g['H']),8),True)}
            for m in(4,5,6): W=gga(g,s,m);r[f'PM{m}']=plan(g,O,P,T,cap,W,True);assert W.min()>=2
            print(d.split('/')[1],P,T,{a:(q['reach'],q['end']['s'] if a in('J','PM4') else '',q['end']['k'],len(q['ev'])) for a,q in r.items()})
