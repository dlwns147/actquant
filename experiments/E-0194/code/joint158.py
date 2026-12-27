"""joint158.py (step 158): memory schedules given as a TABLE per row, on fixed texts or free runs; state heads and KV blocks go down one by one. Text of the driver = joint157.py's (read at run time through its own text(), nothing is edited) + one kind:
  Tab  spec row meta.tab = [[n, {"s": [[x, ..], ..], "k": [[b, w], ..], "new": w}], ..], every key may be left out. After the step that brings the row to n cached tokens (n a multiple of 128 above the prompt; or n = the prompt's length: before the first step):
         new  width at which the block completed at n and later ones are written (4 at the start)
         s    groups of state heads, x = layer * 32 + head, go from store 1 (U8 + U8h) to store 2 (HX1017 + HX1017_u2), each once; the other heads of the layer stay (state158.py)
         k    KV block b (0 = oldest) to width w, any block, any order: 4 > 3 by drv3.merge3, 3 > 2 by the signed code, 4 > 2 = both in turn, as in arms H / JK
       Before anything goes down the row is arm R: state in store 1, KV at 4 bit. Bytes = 96 (24 counters of the row) + sum over heads of codes, scales, queue at the head's present width + window + blocks
  Kinds of joint157.py (HkR = the reference R, ..) run too, through the same per-head gate. tap157.py records as before; crc per head and the head ledger are in OUT.s158.npz
usage: joint158.py --spec S --out O | joint158.py cpu158 (needs specs/c158.json)"""
import os,sys
HERE=os.path.dirname(os.path.abspath(__file__))
def tabrow(Row,c1,c2,WIN,HB):
    """ledger of a Tab row on top of the driver's Row; c1, c2: bytes of every head in store 1, 2 (768 each)"""
    class Tab(Row):
        def __init__(s,nb,M,p,tab):
            s.tab={int(n):dict(e) for n,e in tab};assert len(s.tab)==len(tab) and all((n%128==0 and n>=256 and n>p) or n==p for n in s.tab) and all(set(e)<={'s','k','new'} for e in s.tab.values()),('table',p,sorted(s.tab))
            s.p=p;s.sb=96+sum(c1);s.at={};s.cv=[];s.ncv=0;Row.__init__(s,'Tab',nb,M,p);assert s.x and s.h
        def now(s): return s.sb+WIN+sum(HB('Tab',w) for w in s.b)
        def act(s,n):
            e=s.tab.pop(n,{});s.ev=[];s.cv=[list(g) for g in e.get('s',[])]
            for b,w in e.get('k',[]):
                assert 0<=b<len(s.b) and w in(2,3) and s.b[b]>w,('KV block cannot go there',n,b,w,s.b[b] if 0<=b<len(s.b) else None)
                while s.b[b]>w: s.b[b]-=1;s.ev.append((b,s.b[b]));s.log.append((n,b,s.b[b]))
            for x in(x for g in s.cv for x in g): assert 0<=x<768 and x not in s.at,('state head goes down once',n,x);s.at[x]=n;s.sb+=c2[x]-c1[x]
            s.ncv+=len(s.cv)
            if s.x and len(s.at)==768: s.x=False;s.sx=n
            s.first=s.first or (n if 2 in s.b else None)
        def add(s,k,n):
            s.ph=s.tab.get(n,{}).get('new',s.ph);assert s.ph in(3,4) and k==1 and n%128==0;s.wn=s.ph;s.b.append(s.ph);s.slot.append(s.a);s.a+=1;s.act(n);return []
        def where(s): return [[32*q+h in s.at for h in range(32)] for q in range(24)]
    return Tab
def text():
    import joint157;s,F=joint157.text();i=s.index('# ---------------------------------------------------------------- code')
    s=s[:i]+"_c=[None];TAB=lambda *a:_c[0](*a)\n"+s[i:]
    for a,b in(("CPUT=sys.argv[1:]==['cpu157'];CPS='c157'","CPUT=sys.argv[1:]==['cpu158'];CPS='c158'"),("'HkC','HkR');ARMS=","'HkC','HkR','Tab');ARMS="),("os.environ['E93_MF']='9'","os.environ['E93_MF']='8'"),
        ("import replay104 as R,two139u as V2","import replay104 as R,two139u as V2,state158 as S158,joint158 as D158"),
        ("j='LzU' if x['meta']['j'] in JT else 'LzO')) for x in rows]);","j='LzU' if x['meta']['j'] in JT else 'LzO')) for x in rows]);S158.install(len(rows));"),
        ("q,x0 and not L.x);assert L.a==a0","q,(L.cv if L.j=='Tab' else [None] if x0 and not L.x else []));assert L.a==a0"),
        ("e=T.err[r]=V2.convert(s,sl,r,ap0);J.nc[r]=J.nc.get(r,0)+1;","e=conv(s,sl,r,cx,int(sl.lens[r]));"),
        ("ok=V2.okmode(sl,r,L.x) and all(","ok=S158.ok(sl,r,np.array(L.where()) if L.j=='Tab' else np.full((24,32),not L.x)) and all("),
        ("assert V2.nbytes(eng.state_store.lay)==XB and V2.nbytes(V2.W.L)==PB,'plan bytes'","assert V2.nbytes(eng.state_store.lay)==XB and V2.nbytes(V2.W.L)==PB,'plan bytes';c1,c2=(sum((S158.cost(D[q]) for q in range(24)),[]) for D in(eng.state_store.lay,V2.W.L));assert 96+sum(c1)==XB and 96+sum(c2)==PB;_c[0]=D158.tabrow(Row,c1,c2,WIN,HB)"),
        ("L=J.led[r]=Row(j[r],sl.done[r]//128,M[r],plen[r],rows[r]['meta'].get('pmk'))","L=J.led[r]=TAB(sl.done[r]//128,M[r],plen[r],rows[r]['meta']['tab']) if j[r]=='Tab' else Row(j[r],sl.done[r]//128,M[r],plen[r],rows[r]['meta'].get('pmk'))"),
        ("            J.nst+=1;return st(sl,toks,m)","            if not J.nst: start(eng,sl)\n            J.nst+=1;return st(sl,toks,m)"),
        ("        def step(sl,toks,m=None):\n            if not J.led:","        def start(s,sl):      # table entries at the prompt's end\n            for r,L in J.led.items():\n                if L.j=='Tab' and plen[r] in L.tab:\n                    L.act(plen[r]);[hdown(s,r,z,w,CHK or r==0) for z,w in L.ev];conv(s,sl,r,L.cv,plen[r])\n        def step(sl,toks,m=None):\n            if not J.led:"),
        ("    BR.apply185=apply\n","    BR.apply185=apply\n    def conv(s,sl,r,G,n):      # G: groups of heads, None = all; [] when only KV goes down at the prompt's end\n        e=[]\n        for g in G:\n            e=S158.convert(s,sl,r,g,n,CHK,tally,J.bad);J.nc[r]=J.nc.get(r,0)+1;L=J.led[r];print(f'[s158] row {r} {rows[r][\"rid\"]}: {len(e)} state heads to store 2 at {n} tokens, KV blocks at 4 / 3 / 2 bit {[L.b.count(w) for w in(4,3,2)]}, ledger {L.now()}, relative squared error median {np.median(e):.5f}',flush=True)\n        return e\n"),
        ("bad+=V2.finish(out,np.array(p),la,np.array([-1 if l.sx is None else l.sx for l in L]))","bad+=S158.finish(out,p,la,np.array([[[l.at.get(32*q+h,-1) for h in range(32)] for q in range(24)] if l.j=='Tab' else np.full((24,32),p[r] if j[r] not in JT else -1 if l.sx is None else l.sx) for r,l in enumerate(L)]));bad+=[('table entries that never came',r,sorted(l.tab)) for r,l in enumerate(L) if l.j=='Tab' and any(n<=la[r] for n in l.tab)]"),
        ("if J.nc.get(r,0)!=(L[r].sx is not None)]","if J.nc.get(r,0)!=(L[r].ncv if j[r]=='Tab' else L[r].sx is not None)]"),
        ("import cpu157;cpu157.go(","import cpu158;cpu158.go(")): assert s.count(a)==1,(s.count(a),a);s=s.replace(a,b)
    return s,F
def wrap(g):
    """tap157's records + a crc of every head's bytes"""
    import tap157,state158 as S,numpy as np;tap157.wrap(g);old=tap157.stored
    def stored(sl,live):
        if S.X.crc is None: S.X.crc=np.zeros((*tap157.T.crc.shape[:2],24,32),np.uint32)
        old(sl,live);S.stored(sl,live)
    tap157.stored=stored;return tap157
if __name__=='__main__':
    _t,__file__=text();__name__='joint158_driver'
    exec(compile(_t,'joint158(joint144.py)','exec'),globals());__name__='__main__';_w=wrap(globals())
    if CPUT: import cpu158;cpu158.go(sys.modules['__main__'])
    else: main();assert _w.T.done
