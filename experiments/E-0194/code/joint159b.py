"""joint159b.py (step 159 B): joint158.py (its text through its own text(), nothing is edited) with MIDDLE WIDTHS for single state heads: 8 bit > 6 > 4 > last width. Spec head: 'mid' = [["U6", "U6h"], ["U4", "U4h"]] (plan, constants; left out or [] = the stores of joint158.py)
  Tab row meta.tab = [[n, {"m": [[w, [x, ..]], ..], "s": [[x, ..], ..], "k": [[b, w], ..], "new": w}], ..]; s, k, new, n as in joint158.py (s: heads to the last store, from whichever width they have); new:
         m    groups of heads that go to the middle width w. Allowed: w below the present width, above the last width of the head, and w's constants serve the head ('use' of the constants' file). A head moves at most once a token
       A table without m is a table of joint158.py: same rows, bit for bit (smoke s159b)
  Bytes = 96 + sum over heads of codes, scales, queue at the head's PRESENT width + window + blocks. Records as joint158.py; per head: OUT.s159.npz (state159b.py) in place of OUT.s158.npz
usage: joint159b.py --spec S --out O | joint159b.py cpu159b (needs specs/c159b.json)"""
import os,sys
def tabrow(Row,CB,WIN,HB,wid,use,last):
    """CB: bytes of every head in store 0 (8 bit), 1 (last), 2.. (middle widths wid); use: per middle store [768] allowed; last [768] last widths"""
    class Tab(Row):
        def __init__(s,nb,M,p,tab):
            s.tab={int(n):dict(e) for n,e in tab};assert len(s.tab)==len(tab) and all((n%128==0 and n>=256 and n>p) or n==p for n in s.tab) and all(set(e)<={'s','k','new','m'} for e in s.tab.values()),('table',p,sorted(s.tab))
            s.p=p;s.sb=96+sum(CB[0]);s.at={};s.hw={};s.path=[];s.cv=[];s.ncv=0;Row.__init__(s,'Tab',nb,M,p);assert s.x and s.h
        def now(s): return s.sb+WIN+sum(HB('Tab',w) for w in s.b)
        def act(s,n):
            e=s.tab.pop(n,{});s.ev=[];s.cv=[(list(g),int(w)) for w,g in e.get('m',[])]+[(list(g),None) for g in e.get('s',[])];seen=set()
            for b,w in e.get('k',[]):
                assert 0<=b<len(s.b) and w in(2,3) and s.b[b]>w,('KV block cannot go there',n,b,w,s.b[b] if 0<=b<len(s.b) else None)
                while s.b[b]>w: s.b[b]-=1;s.ev.append((b,s.b[b]));s.log.append((n,b,s.b[b]))
            for g,w in s.cv:
                for x in g:
                    k=s.hw.get(x,0);h=8 if k==0 else wid[k-2] if k>1 else 0;to=1 if w is None else 2+wid.index(w);assert 0<=x<768 and x not in seen and k!=1,('a head moves once a token and never after its last width',n,x);seen.add(x)
                    assert w is None or (last[x]<w<h and use[to-2][x]),('not a middle width of this head',n,x,w,h,last[x]);s.hw[x]=to;s.sb+=CB[to][x]-CB[k][x];s.path.append((n,x,w))
                    if to==1: s.at[x]=n
            s.ncv+=len(s.cv)
            if s.x and len(s.at)==768: s.x=False;s.sx=n
            s.first=s.first or (n if 2 in s.b else None)
        def add(s,k,n):
            s.ph=s.tab.get(n,{}).get('new',s.ph);assert s.ph in(3,4) and k==1 and n%128==0;s.wn=s.ph;s.b.append(s.ph);s.slot.append(s.a);s.a+=1;s.act(n);return []
        def where(s): return [[s.hw.get(32*q+h,0) for h in range(32)] for q in range(24)]
    return Tab
def text():
    import joint158;s,F=joint158.text()
    for a,b in(("CPUT=sys.argv[1:]==['cpu158'];CPS='c158'","CPUT=sys.argv[1:]==['cpu159b'];CPS='c159b'"),("state158 as S158,joint158 as D158","state159b as S158,joint159b as D158"),("S158.install(len(rows));","S158.install(len(rows),SPEC.get('mid',[]));"),
        ("_c[0]=D158.tabrow(Row,c1,c2,WIN,HB)","_c[0]=D158.tabrow(Row,[c1,c2,*S158.midcost()],WIN,HB,S158.X.wid,[u.ravel() for u in S158.X.use],sum((list(map(int,V2.W.L[q].bits)) for q in range(24)),[]))"),
        ("print(f'[s158] row {r}","print(f'[s159] row {r}"),("state heads to store 2 at {n} tokens","state heads to {\"their last width\" if not isinstance(g,tuple) or g[1] is None else str(g[1])+\" bit\"} at {n} tokens"),
        (" for r,l in enumerate(L)]));bad+=[('table entries"," for r,l in enumerate(L)]),{r:l.path for r,l in enumerate(L) if l.j=='Tab'});bad+=[('table entries"),
        ("import cpu158;cpu158.go(","import cpu159b;cpu159b.go(")): assert s.count(a)==1,(s.count(a),a);s=s.replace(a,b)
    return s,F
def wrap(g):
    """tap157's records + a crc of every head's bytes"""
    import tap157,state159b as S,numpy as np;tap157.wrap(g);old=tap157.stored
    def stored(sl,live):
        if S.X.crc is None: S.X.crc=np.zeros((*tap157.T.crc.shape[:2],24,32),np.uint32)
        W=S.W;keep=W.d;A=sl.state['S']
        for r in live:      # tap157 takes the row's first or last store; a layer whose heads are all at middle widths: the first middle store in use
            try:
                if S.X.M: W.d={j:next((m.d[j] for m in(W,*S.X.M) if int((keep if m is W else m.d)[j]['mode'][r])>=2),keep[j]) if int(A[j]['mode'][r])<2 else keep[j] for j in keep}
                old(sl,[r])
            finally: W.d=keep
        S.stored(sl,live)
    tap157.stored=stored;return tap157
if __name__=='__main__':
    _t,__file__=text();__name__='joint159b_driver'
    exec(compile(_t,'joint159b(joint144.py)','exec'),globals());__name__='__main__';_w=wrap(globals())
    if CPUT: import cpu159b;cpu159b.go(sys.modules['__main__'])
    else: main();assert _w.T.done
