"""joint164m.py (step 164 M): joint164.py's driver (plan A2, U8 + U8a, extra loss A2F, a KV width per KV head) with the MIDDLE WIDTHS of joint159b.py / state159b.py for single state heads: 8 bit > 6 > 4 > last width. Both texts are read at run time, nothing is edited. Spec head 'mid' = [["U6","U6a"],["U4","U4a"]] (con164m.py; left out = no middle store)
  table entry   {"m": [[w, [x, ..]], ..], "s": [[x, ..], ..], "l": [..], "via3": 1}: m, s as joint159b.py (a head moves at most once a token), l as joint164.py. Tables without l: joint159b.py's rows (k, new, m, s)
  extra loss    A2F acts in whichever store the head is in (first, last, middle), from the first decoded token to the row's own </think>, before state159b's own loss x of a middle width
OUT.s159.npz (state159b.py) in place of OUT.s158.npz; OUT.loss.npz want / acc have one entry a store: 0 first, 1 last, 2 .. middle; the rest as joint164.py
usage: joint164m.py --spec S --out O [--tap] | joint164m.py cpu164m (needs specs/c164m.json)"""
import os,sys
from joint159b import tabrow
def unitrow(Row,CB,WIN,HB,wid,use,last):
    """joint164.py's unit row for the KV + joint159b.py's heads for the state"""
    import joint164;U=joint164.unitrow(Row,CB[0],CB[1],WIN)
    class UnitM(U):
        def __init__(s,nb,M,p,tab): s.st={int(n):{k:e[k] for k in('m','s') if k in e} for n,e in tab};s.hw={};s.path=[];assert all(set(e)<={'s','l','via3','m'} for _,e in tab);U.__init__(s,nb,M,p,[[n,{k:v for k,v in e.items() if k in('l','via3')}] for n,e in tab])
        def act(s,n):
            U.act(s,n);e=s.st.pop(n,{});s.cv=[(list(g),int(w)) for w,g in e.get('m',[])]+[(list(g),None) for g in e.get('s',[])];seen=set()
            for g,w in s.cv:
                for x in g:
                    k=s.hw.get(x,0);h=8 if k==0 else wid[k-2] if k>1 else 0;to=1 if w is None else 2+wid.index(w);assert 0<=x<768 and x not in seen and k!=1,('a head moves once a token and never after its last width',n,x);seen.add(x)
                    assert w is None or (last[x]<w<h and use[to-2][x]),('not a middle width of this head',n,x,w,h,last[x]);s.hw[x]=to;s.sb+=CB[to][x]-CB[k][x];s.path.append((n,x,w))
                    if to==1: s.at[x]=n
            s.ncv+=len(s.cv)
            if s.x and len(s.at)==768: s.x=False;s.sx=n
        def where(s): return [[s.hw.get(32*q+h,0) for h in range(32)] for q in range(24)]
    return UnitM
def text():
    import joint164;s,F=joint164.text();N="(2+len(SPEC.get('mid',[])))"
    for a,b in(("CPUT=sys.argv[1:]==['cpu164'];CPS='c164'","CPUT=sys.argv[1:]==['cpu164m'];CPS='c164m'"),("import cpu164;cpu164.go(","import cpu164m;cpu164m.go("),("state158 as S158,joint158 as D158","state159b as S158,joint164m as D158"),("S158.install(len(rows));","S158.install(len(rows),SPEC.get('mid',[]));"),
        ("_c[0]=D164.both(D158.tabrow(Row,c1,c2,WIN,HB),D164.unitrow(Row,c1,c2,WIN))","_a=(Row,[c1,c2,*S158.midcost()],WIN,HB,S158.X.wid,[u.ravel() for u in S158.X.use],sum((list(map(int,V2.W.L[q].bits)) for q in range(24)),[]));_c[0]=D164.both(D158.tabrow(*_a),D158.unitrow(*_a))"),
        ("print(f'[s158] row {r}","print(f'[s159] row {r}"),("state heads to store 2 at {n} tokens","state heads to {\"their last width\" if not isinstance(g,tuple) or g[1] is None else str(g[1])+\" bit\"} at {n} tokens"),
        (" for r,l in enumerate(L)]));bad+=[('table entries"," for r,l in enumerate(L)]),{r:l.path for r,l in enumerate(L) if l.j=='Tab'});bad+=[('table entries"),
        # the extra loss over all stores
        ("for k,(l,s) in enumerate(((L,d),(V2.W.L[j],V2.W.d[j]))):","for k,(l,s) in enumerate(((L,d),(V2.W.L[j],V2.W.d[j]),*((w.L[j],w.d[j]) for w in S158.X.M))):"),("hb=S158.X.hb[j];u=(XL.m*(s['mode']>=2))[:,None]*(hb if k else ~hb)","u=(XL.m*(s['mode']>=2))[:,None]*(S158.X.at[j]==k)"),
        ("XL.want=np.zeros((2,N,24,32),np.int32)",f"XL.want=np.zeros(({N},N,24,32),np.int32)"),("assert s0 is S158.step158","assert s0 is S158.step159"),("XL.acc=torch.zeros(2,24,len(XL.on),32",f"XL.acc=torch.zeros({N},24,len(XL.on),32"),
        ("for k,(L,d) in enumerate(((XL.lay[z],S[z]),(V2.W.L[z],V2.W.d[z]))):","for k,(L,d) in enumerate(((XL.lay[z],S[z]),(V2.W.L[z],V2.W.d[z]),*((w.L[z],w.d[z]) for w in S158.X.M))):"),
        ("            d['aux'][r]=(q.float()*(1+XL.F[k,z][r]*on)).to(q.dtype)\n","            d['aux'][r]=(q.float()*(1+XL.F[k,z][r]*on)).to(q.dtype)\n            if k>1: d['aux'][r]=(d['aux'][r].float()*(1+S158.X.M[k-2].F[z][0])).to(q.dtype)\n"),
        ("    return torch.where(S158.X.hb[z][r][:,None,None],o[1],o[0])","    a=S158.X.at[z][r];y=o[0]\n    for k in range(1,len(o)): y=torch.where((a==k)[:,None,None],o[k],y)\n    return y"),
        ("low=S158.X.ct[r]>=0\n","low=S158.X.arr[:,r].argmax(0)      # store of every head: the latest arrival\n"),("if XL.on[r]: XL.want[1,r]+=low;XL.want[0,r]+=~low","if XL.on[r]:\n            for k in range(len(XL.want)): XL.want[k,r]+=low==k"),
        ("1 if low[z].all() else 2 if low[z].any() else 0,xl_both(S,r,z)))","low[z],xl_both(S,r,z)))"),
        ("e=M0.square().sum((1,2));i=e>0;w=1+torch.tensor(XL.X[r,z],device=y.device).double()*bool(XL.on[r]);","e=M0.square().sum((1,2));i=e>0;mx=torch.tensor([1. if a<2 else 1+float(S158.X.M[a-2].F[z][0][S158.X.M[a-2].L[z].heads[h][2]+200]) for h,a in enumerate(k)],device=y.device).double();md=torch.tensor(k>1,device=y.device);k=1 if (k==1).all() else 2 if (k>0).any() else 0;w=(1+torch.tensor(XL.X[r,z],device=y.device).double()*bool(XL.on[r]))*mx;"),
        ("float((c-w[i]).abs().max()),float(c.min())))","float((c-w[i]).abs().max()),float(torch.where(md[i],torch.ones_like(c),c).min())))      # smallest slope: heads in middle stores have their own loss and are left out"),
        ("second {int(XL.want[1].sum())}, as","second {int(XL.want[1].sum())}, middle {[int(v.sum()) for v in XL.want[2:]]}, as")): assert s.count(a)==1,(s.count(a),a);s=s.replace(a,b)
    return s,F
def wrap(g):
    """records of tap157.py + crc of every state head (joint159b.py) and of every KV unit (joint164.py)"""
    import joint158,joint159b,joint164;keep=joint158.wrap;joint158.wrap=joint159b.wrap
    try: return joint164.wrap(g)
    finally: joint158.wrap=keep
if __name__=='__main__':
    TAP='--tap' in sys.argv
    if TAP: sys.argv.remove('--tap')
    _t,__file__=text();_W=wrap;__name__='joint164m_driver'
    exec(compile(_t,'joint164m(joint144.py)','exec'),globals());__name__='__main__'
    if TAP: _w=_W(globals())
    if CPUT: import cpu164m;cpu164m.go(sys.modules['__main__'])
    else:
        main()
        if TAP: assert _w.T.done
