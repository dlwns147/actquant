"""joint207.py (step 207, arm V): joint187.py's text (arm X; read at run time, not edited) in which a state head's place is (bits, K), K = length of its FP8 write queue in {0, 2, 4, 8}; one queue with the KV units by damage a freed byte (plan207.py). KV code, window, caps, items, seeds, quad phase, RSR, sampling: X's code
SPEC head  X's + "k0": [768 K at 8 bit, every row's start]; X's stores (mid), constants (cmp U8z) and menu stay
TABLE      {"v": [[w, K, [heads]], ..], "l": [KV units as before]}; "m" and "s" are refused. A head moves at most once a token: to fewer bits with any K, or at the same bits to a smaller K; its bytes fall every time
LEDGER     state = 96 + sum over heads of cost(w) + 264 (K - 8), cost(w) = codes + scales + 8 queue entries of 264 B as in X; the full K entries from the step on, filled or not
LAW        K = 8: X's constants; K < 8: V207_cmp.npz (law207.py). A row that needs one that is not there is refused
Runs through go207.py refill207.py --driver joint207"""
KB=264
def unitrow(D164,WIN,held,Row,CB,wid,use,k0):
    import joint179w;U=joint179w.unitrow(D164,WIN,held,Row,CB,wid,use);k0=[int(k) for k in k0];assert len(k0)==768 and set(k0)<={0,2,4,8}
    class UnitV(U):
        def __init__(s,nb,M,p,tab):
            assert all(set(e)<={'v','l'} for _,e in tab),'tables of arm V only';U.__init__(s,nb,M,p,[[n,{k:v for k,v in e.items() if k=='l'}] for n,e in tab]);s.vt={int(n):e['v'] for n,e in tab if 'v' in e};s.hk=list(k0);s.vp=[];s.sb+=KB*sum(k-8 for k in k0)
        def act(s,n):
            U.act(s,n);e={};seen=set()
            for w,K,g in s.vt.pop(n,[]): e.setdefault(int(w),[]).extend((int(x),int(K)) for x in g)
            s.cv=[([x for x,_ in g],(w,[K for _,K in g])) for w,g in e.items()]      # one conversion a width, as in X
            for g,(w,Ks) in s.cv:
                to=0 if w==8 else 2+wid.index(w)
                for x,K in zip(g,Ks):
                    k=s.hw.get(x,0);h=8 if k==0 else wid[k-2];d=CB[to][x]-CB[k][x]+KB*(K-s.hk[x]);assert 0<=x<768 and x not in seen and K in(0,2,4,8),('a head moves once a token',n,x);seen.add(x)
                    assert d<0 and (w<h or w==h and K<s.hk[x]) and (to==0 or use[to-2][x]),('not a step this head may make',n,x,(h,s.hk[x]),(w,K),d);s.sb+=d;s.hk[x]=K;s.vp.append((n,x,w,K))
                    if to!=k: s.hw[x]=to;s.path.append((n,x,w))
            s.ncv+=len(s.cv)
        def where(s): return [[s.hw.get(32*q+h,0)+16*s.hk[32*q+h] for h in range(32)] for q in range(24)]
    return UnitV
def text():
    import joint187;s,F=joint187.text()
    for a,b in(("state179 as S158,joint179w as D158","state207 as S158,joint207 as D158"),("S158.menu(SPEC);","S158.menu(SPEC);S158.starts(SPEC['k0']);"),("W9.held,Row,_a[1],_a[4],_a[5])","W9.held,Row,_a[1],_a[4],_a[5],SPEC['k0']);S158.served({(h,w,K) for x in RF_ROWS() for _,e in x['meta']['tab'] for w,K,g in e.get('v',[]) for h in g}|{(h,8,int(k)) for h,k in enumerate(SPEC['k0'])})"),
        ("{r:l.path for r,l in enumerate(L) if l.j=='Tab'});","{r:l.path for r,l in enumerate(L) if l.j=='Tab'},{r:l.vp for r,l in enumerate(L)});"),
        ("bad+=[('table entries that never came',r,sorted(l.tab)) for r,l in enumerate(L) if l.j=='Tab' and any(n<=la[r] for n in l.tab)];","bad+=[('table entries that never came',r,sorted(l.tab)) for r,l in enumerate(L) if any(n<=la[r] for n in(*l.tab,*l.vt))];"),
        ("str(g[1])+\" bit\"","str(g[1][0])+\" bit, K \"+str(sorted(set(g[1][1])))"),
        ("print('[j187] arm Y: state constants'","print('[j207] arm V: K = 8 as arm X, state constants'"),
        # the state's bytes at the prompt's end: as before, all heads at 8 bit; K from k0
        ("def finish(out):\n","def RF_ROWS(): return SPEC['rows']\ndef finish(out):\n")): assert s.count(a)==1,('joint207: the text has changed',s.count(a),a[:90]);s=s.replace(a,b)
    return s,F
