"""con177.py (host, numpy; pt / pttest: container, torch): step 177, last widths of the 768 state heads by our score R at A2's bytes, with A2F's forgetting law held in every head
  WIDTHS   least sum of R = max(mean I, mean S^2) (p164h, all 32 texts, as wid171.py) over widths 2 3 4 6 8 with bytes <= A2's (6,998,368, queue and 96 B of counters in it). Exact: every width costs a multiple of 256 B above 2 bit, so a table over the bytes finds the optimum (wid171's integer program stops at a gap of 1e-4)
  TARGET   a* b* c* of a head = the law MEASURED for A2F: plan A2 + constants A2 with the extra loss on (s149lf, 16 fit texts); a* > 0 -> 0, b* c* shrunk by their jackknife error, as mk142.const did for the older targets
  CONSTANTS of a head whose width is not A2's: con159b.make's formula from the law of that width with its own constants (U{w}u): x = min(0, (1 + a*) / (1 + a_u) - 1); 1 + bh = (1 + bh_u)(1 + b*) / (1 + b_u) / (1 + x); 1 + ch = (1 + ch_u)(1 + c*) / (1 + c_u); ah = 0
           x is the WHOLE loss of a write while thinking, A2F's own loss in it. A head at A2's width keeps A2_cmp and RES78 A2F exactly. kap .5 for all: the codec takes one kap a store and A2's heads were measured with .5 (con159b had 127 at 6 bit)
  UNSERVED con159b.make's list: singular fit; the plain codec loses over half (a or b < -.5); content would have to be added (> .01); constant at a bound. The head is fixed at A2's width and the program solved again until all changed heads are served
           share = bytes by which unserved heads were to change, over those of the first W. More than .20: STOP, nothing is written (exit 3)
           --rule nohalf leaves 'loses over half' out. It is NOT the frozen list; it is here to show what hangs on that one reason, and needs a decision before it is used
  plan [--rule R]   the table, no file       const [--rule R]   wid177.json (code), W177_cmp.npz (E-0191/out/coef)      pt   E-0194/W177.pt
  spec     s177lRv (A2F, law149.py) and s177lWv (law159b.py) on the 16 unused texts; s177lW on the fit texts (only for the refit)
  law [2]  verdict over the changed heads, limits of 159B: a at most .25 of the distance without loss, b and c mean absolute and signed at most .03; by width told      refit   one secant step from s177lW -> W1772_cmp.npz, s177lW2v
  test     host: bytes; optimum = HiGHS; W := A2 gives A2F's widths, constants, loss and law table back     pttest   container: the plan file from A2's widths = A2.pt"""
import os,sys,json,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE)
import con159b as C9
from con159b import A_,CO,LAW,R as SP,E,fit,gram,LIM
WD=np.array([2,3,4,6,8]);COST=np.where(WD==2,7488,2048*WD+2624);UNIT=(COST-COST[0])//256;CAP=6998368;Q=np.arange(768);STOP=.20;WF=HERE+'/wid177.json'
A2=np.array(json.load(open(HERE+'/wid161.json'))['A2']);IA=np.searchsorted(WD,A2);nb=lambda i:int(COST[i].sum())+96
WHY=('singular fit','loses over half','adds content','bound');RULE={'159B':WHY,'nohalf':tuple(w for w in WHY if w!='loses over half')}
def price():
    z=[np.load(A_+f'E-0191/out/f/p164h_s0_{p}.npz') for p in('0-8','8-16','16-24','24-32')];g=lambda k:np.concatenate([x[k] for x in z]);m=lambda v:v.mean((0,1));assert len(g('rids'))==32
    return np.maximum(m(g('st_I').sum(-1).reshape(32,3,768,5)/2),m(g('st_S1').reshape(32,3,768,5)**2/2))
def solve(P,fix=None,cap=CAP):
    """index of the width of every head, least sum of P within cap; fix [768]: index or -1"""
    n=(cap-96-768*int(COST[0]))//256;f=np.zeros(n+1);ch=np.zeros((768,n+1),np.int8)
    for h in range(768):
        b=np.full(n+1,np.inf)
        for j in(range(5) if fix is None or fix[h]<0 else [fix[h]]):
            k=UNIT[j];v=np.full(n+1,np.inf);v[k:]=f[:n+1-k]+P[h,j];q=v<b;b[q]=v[q];ch[h,q]=j
        f=b
    assert np.isfinite(f[n]);o=np.zeros(768,int);r=n
    for h in range(767,-1,-1): o[h]=ch[h,r];r-=UNIT[o[h]]
    return o
def target():
    G=gram(E+'s149lf');x,ok=fit(G);n=len(G);assert n==16;J=np.stack([fit(np.delete(G,t,0))[0] for t in range(n)]);t=x*np.maximum(0,1-(n-1)/n*((J-J.mean(0))**2).sum(0)/np.maximum(x**2,1e-30));t[...,0]=np.minimum(x[...,0],0);return t.reshape(768,3),ok.ravel()
def table():
    """constants of every head at every width [768, 5] and the reasons against them"""
    t,okt=target();Z=[np.load(CO+f'U{w}u_cmp.npz') for w in WD];L=[fit(gram(LAW+f'U{w}u')) for w in WD];Y=[fit(gram(LAW+f'U{w}')) for w in WD];st=lambda v:np.stack([np.asarray(q,float).reshape(768,-1) for q in v],1)
    assert all(float(z['kap'])==.5 and float(z['tau'])==.05 and not z['ah'].any() for z in Z);u,r=st([l[0] for l in L]),st([y[0] for y in Y]);bu,cu=(st([z[k] for z in Z])[...,0] for k in('bh','ch'));ok=(st([l[1] for l in L])*st([y[1] for y in Y]))[...,0]>0
    want=(1+t[:,None,0])/np.maximum(1+u[...,0],1e-3)-1;x=np.minimum(want,0);b=(1+bu)*(1+t[:,None,1])/np.maximum(1+u[...,1],.2)/(1+np.maximum(x,-.9))-1;c=(1+cu)*(1+t[:,None,2])/np.maximum(1+u[...,2],.2)-1
    return dict(x=x,b=b,c=c,law=u,no=dict(zip(WHY,(~ok|~okt[:,None],(r[...,:2]<-.5).any(-1),want>.01,(b<=-.5)|(b>=3)|(c<=-.5)|(c>=3)|(x<-.5)))))
def search(P,T,rule):
    no=np.any([T['no'][k] for k in RULE[rule]],0);fix=np.full(768,-1);w=w0=solve(P);d=lambda w:np.abs(COST[w]-COST[IA]);U={}
    while True:
        m=(w!=IA)&no[Q,w]
        if not m.any(): break
        U.update({int(h):(int(w[h]),int(d(w)[h])) for h in np.nonzero(m)[0]});fix[m]=IA[m];w=solve(P,fix)
    return w0,w,U,sum(v for _,v in U.values())/max(1,d(w0).sum())
def show(P,T,rule):
    w0,w,U,s=search(P,T,rule);h=lambda i:dict(zip(WD.tolist(),np.bincount(i,minlength=5).tolist()));r=lambda i:P[Q,i].sum()
    for n,i in(('A2',IA),('W, first program',w0),(f'W after the unserved heads ({rule})',w)): print(f'{n}: heads by width {h(i)}, {nb(i)} B, R {r(i):.2f} ({r(i)/r(IA):.3f} of A2); other width than A2 {int((i!=IA).sum())} heads, {int(np.abs(COST[i]-COST[IA]).sum())} B')
    k=list(U);j=np.array([U[a][0] for a in k],int);print(f'unserved {len(U)} heads, by the width they were to get {h(j)}, reasons (may overlap)',{q:int(T["no"][q][k,j].sum()) if k else 0 for q in RULE[rule]},f'; bytes {sum(v for _,v in U.values())} = {s:.3f} of the first W\'s changed bytes, limit {STOP}')
    if s>STOP: print('STOP: the law cannot be held at these widths')
    return w,s
def pack(w,T):
    """-> bh, ch, x as the codec and the law run read them"""
    z=np.load(CO+'A2_cmp.npz');X=np.load(CO+'RES78.npz')['A2F'];m=(w!=IA).reshape(24,32);g=lambda k:T[k][Q,w].reshape(24,32);assert not z['ah'].any() and float(z['kap'])==.5
    return dict(ah=z['ah'],bh=np.where(m,g('b'),z['bh']).astype(np.float32),ch=np.where(m,g('c'),z['ch']).astype(np.float32),x=np.where(m,g('x'),X),use=m,kap=.5,tau=.05)
def new(f,d):
    if os.path.exists(f): o=np.load(f);assert all(np.array_equal(o[k],d[k]) for k in d),(f,'is there with other values: not overwritten')
    else: np.savez(f,**d)
def const(rule):
    P,T=price(),table();w,s=show(P,T,rule)
    if s>STOP: print('nothing written');sys.exit(3)
    v=dict(W177=WD[w].tolist(),rule=rule);assert not os.path.exists(WF) or json.load(open(WF))==v,(WF,'is there with other widths');json.dump(v,open(WF,'w'));new(CO+'W177_cmp.npz',dict(pack(w,T),plan='W177',target=target()[0].reshape(24,32,3)));print('written',WF,CO+'W177_cmp.npz')
def widths(): return np.searchsorted(WD,json.load(open(WF))['W177'])
def planfile(v):
    import torch;p=torch.load(A_+'E-0194/A2.pt',map_location='cpu',weights_only=False);[p['plan'][k][0].copy_(torch.as_tensor(v[32*i:32*i+32]).to(p['plan'][k][0].dtype)) for i,k in enumerate(sorted(p['plan']))];return p
def pt():
    import torch;f=A_+'E-0194/W177.pt';assert not os.path.exists(f),(f,'is there');torch.save(planfile(WD[widths()]),f);print('written',f)
def rows(n,res): d=json.load(open(SP+n+'.json'))['rows'];assert len(d)==48 and all(x['meta']['gate']==0 and x['meta']['res']=='A2F' for x in d);return [dict(x,meta=dict(x['meta'],res=res)) for x in d]
def put(n,p,c,r): f=SP+n+'.json';d=dict(plan=p,cmp=c,rows=r);assert not os.path.exists(f) or json.load(open(f))==d,(f,'is there');json.dump(d,open(f,'w'));print(n,p,c,len(r),'rows')
def spec(): widths();put('s177lRv','A2','A2',rows('s153lA2ru','A2F'));put('s177lWv','W177','W177',rows('s153lA2ru','X'));put('s177lW','W177','W177',rows('s149lf','X'))
def verdict(l,h,p,w):
    """laws [768, 3] of W, of A2F and of W's widths without loss"""
    def one(m): d=(l-h)[m];q,s=np.abs(d).mean(0),d.mean(0);a=np.abs(d[:,0]).sum()/max(np.abs((p-h)[m][:,0]).sum(),1e-300);return a<=LIM['a'] and max(q[1],abs(s[1]))<=LIM['b'] and max(q[2],abs(s[2]))<=LIM['c'],f'{int(m.sum())} heads, a {a:.3f} of the distance without loss (limit .25), b c mean absolute {q[1:].round(4).tolist()}, signed {s[1:].round(4).tolist()} (limit .03), further than .1 in b or c {int((np.abs(d[:,1:]).max(1)>.1).sum())}'
    m=w!=IA;ok,s=one(m) if m.any() else (True,'no head changed');print('changed heads:',s)
    for j in np.unique(w[m]): print(f'   told, {WD[j]} bit:',one(m&(w==j))[1])
    d=np.abs(l-h)[~m].mean(0);print(f'   told, heads at A2\'s width (same constants), mean absolute a b c {d.round(4).tolist()}');return ok
def law(v=''): w=widths();f=lambda n:fit(gram(E+n))[0].reshape(768,3);ok=verdict(f(f's177lW{v}v'),f('s177lRv'),table()['law'][Q,w],w);print('S177 LAW','PASS' if ok else 'FAIL');sys.exit(int(not ok))
def refit():
    w=widths();z=np.load(CO+'W177_cmp.npz');m=z['use'];t=z['target'];G=gram(E+'s177lW');l=fit(G)[0];n=len(G);J=np.stack([fit(np.delete(G,i,0))[0] for i in range(n)]);lg=lambda v:np.log(np.maximum(1+v,.2));d={k:z[k] for k in z.files}
    for i,k in((1,'bh'),(2,'ch')): D=lg(l[...,i])-lg(t[...,i]);v=(n-1)/n*((lg(J[...,i])-lg(J[...,i]).mean(0))**2).sum(0);y=np.clip(np.exp(np.log1p(z[k].astype(float))-D*np.maximum(0,1-v/np.maximum(D*D,1e-30)))-1,-.5,3);d[k]=np.where(m,y,z[k]).astype(np.float32)
    d['x']=np.where(m,np.maximum(np.minimum(0,(1+z['x'])*(1+t[...,0])/np.maximum(1+l[...,0],.05)-1),-.499),z['x']);new(CO+'W1772_cmp.npz',d);put('s177lW2v','W177','W1772',rows('s153lA2ru','X'))
def test():
    from scipy.optimize import milp,LinearConstraint,Bounds;P,T=price(),table();w=solve(P);assert nb(IA)==CAP and nb(w)<=CAP;print('bytes: A2',nb(IA),'W',nb(w),'PASS')
    A=np.zeros((768,3840));A[np.repeat(Q,5),np.arange(3840)]=1;r=milp(P.ravel(),integrality=np.ones(3840),bounds=Bounds(0,1),constraints=[LinearConstraint(A,1,1),LinearConstraint(np.tile(COST,768)[None],0,CAP-96)],options=dict(time_limit=6,mip_rel_gap=1e-6));a,b=P[Q,w].sum(),r.fun;assert a<=b*(1+1e-9) and b-a<=2e-4*b;print(f'optimum: table {a:.6f}, HiGHS {b:.6f} PASS')
    F=np.ones((768,5));F[Q,IA]=0;v,_,U,s=search(F,T,'159B');assert (v==IA).all() and not U and s==0;k=pack(v,T);z=np.load(CO+'A2_cmp.npz');X=np.load(CO+'RES78.npz')['A2F'];assert all(k[q].dtype==z[q].dtype and k[q].tobytes()==z[q].tobytes() for q in('ah','bh','ch')) and k['x'].tobytes()==X.tobytes() and float(k['kap'])==float(z['kap']) and float(k['tau'])==float(z['tau']);print('W := A2 (a price that asks for it): widths, ah bh ch, loss, kap, tau = A2_cmp + RES78 A2F, bytes PASS')
    a,b=rows('s153lA2ru','A2F'),rows('s153lA2ru','X');y=lambda q:[dict(x,meta=dict(x['meta'],res=0)) for x in q];assert y(a)==y(b) and np.array_equal(k['x'].astype(np.float32),X.astype(np.float32));l=fit(gram(E+'s149lf'))[0].reshape(768,3);assert verdict(l,l,T['law'][Q,IA],v);print('W := A2: law specs of both arms = the same rows, plan, constants and loss PASS\ncon177 TEST PASS')
def pttest():
    import torch;a=torch.load(A_+'E-0194/A2.pt',map_location='cpu',weights_only=False);b=planfile(A2);assert a.keys()==b.keys() and all(torch.equal(torch.as_tensor(x),torch.as_tensor(y)) for k in a['plan'] for x,y in zip(a['plan'][k],b['plan'][k]));v=A2.copy();v[[0,767]]=8;c=planfile(v);n=sum(int((a['plan'][k][0]!=c['plan'][k][0]).sum()) for k in a['plan']);assert n==int((v!=A2).sum()) and [int(q) for k in sorted(c['plan']) for q in c['plan'][k][0]]==v.tolist();print('con177 PTTEST PASS: plan file from A2 widths = A2.pt, two heads changed =',n)
if __name__=='__main__':
    c,*v=sys.argv[1:];rule=v[v.index('--rule')+1] if '--rule' in v else '159B'
    if c=='plan': show(price(),table(),rule)
    elif c=='const': const(rule)
    else: dict(pt=pt,spec=spec,law=law,refit=refit,test=test,pttest=pttest)[c](*v)
