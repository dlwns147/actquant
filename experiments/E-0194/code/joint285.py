"""joint285.py (step 285): joint207.py's text (arm V; read at run time, not edited) in which a state head's place is (bits 8 6 4 3 2, key rows kept r), every queue of full length. KV code, window, caps, items, seeds, quad phase, RSR, write constants of a width: arm X's code
SPEC head  X's + "by": "page" | "ledger" | "mix" (whole heads by ledger as arm X, heads with fewer rows by page); a row's meta.by285 wins. A "k0" must be 8 everywhere
TABLE      {"w": [[bits, r, [heads]], ..], "l": [KV units as before]}; "v", "m", "s" are refused. A head moves at most once a token: fewer bits, fewer rows or both, never more of either, and its bytes fall
BYTES      cost285: codes 16 b r; ledger bytes 1344 + (B_b - 1344) r / 128 (scales and queue values of a key go with its row, those of a value column stay); page = codes and rest in pages of 256 B of their own, + 4 B a page. State = 96 + all 768 heads. ledger at r = 128 = X's bytes (checked against the stores' layout). BOOKKEEPING: the engine stores full heads
Runs through go285.py refill285.py | refill285p.py --driver joint285"""
BY={8:19008,6:14912,4:10816,3:8768,2:7488};ROWS=(128,112,96,80,64,48)
def cost285(b,r,by):
    if by=='mix': by='ledger' if r==128 else 'page'
    assert by in('page','ledger') and r in ROWS and (BY[b]-1344)*r%128==0,(b,r,by);led=1344+(BY[b]-1344)*r//128;c=16*b*r
    if by=='ledger': return led
    n=-(-c//256)-(-(led-c)//256);return 260*n
def unitrow(D164,WIN,held,Row,CB,wid,use):
    import joint179w;U=joint179w.unitrow(D164,WIN,held,Row,CB,wid,use);bits=[8,None,*wid];assert all(set(CB[k])=={BY[b]} for k,b in enumerate(bits) if b),'the stores of the engine hold other bytes'
    class UnitR(U):
        def __init__(s,nb,M,p,tab,by='ledger'):      # no rule given: only pkv179k's count of KV pages, before the run; ledger = the fewest state bytes = the longest a row can last, so never too few pages
            assert all(set(e)<={'w','l'} for _,e in tab),'tables of (bits, key rows) only';U.__init__(s,nb,M,p,[[n,{k:v for k,v in e.items() if k=='l'}] for n,e in tab]);s.vt={int(n):e['w'] for n,e in tab if 'w' in e};s.by=by;s.hr=[128]*768;s.vp=[];s.sb+=768*(cost285(8,128,by)-BY[8])
        def act(s,n):
            U.act(s,n);e={};seen=set()
            for w,R,g in s.vt.pop(n,[]): e.setdefault(int(w),[]).extend((int(x),int(R)) for x in g)
            s.cv=[([x for x,_ in g],(w,[R for _,R in g])) for w,g in e.items()]      # one conversion a width, as in X
            for g,(w,Rs) in s.cv:
                to=bits.index(w)
                for x,R in zip(g,Rs):
                    k=s.hw.get(x,0);b,r=bits[k],s.hr[x];assert 0<=x<768 and x not in seen,('a head moves once a token',n,x);seen.add(x);d=cost285(w,R,s.by)-cost285(b,r,s.by)
                    assert d<0 and w<=b and R<=r and (to==k or use[to-2][x]),('not a step this head may make',n,x,(b,r),(w,R),d);s.sb+=d;s.hr[x]=R;s.vp.append((n,x,w,R))
                    if to!=k: s.hw[x]=to;s.path.append((n,x,w))
            s.ncv+=len(s.cv)
        def where(s): return [[s.hw.get(32*q+h,0)+16*s.hr[32*q+h] for h in range(32)] for q in range(24)]
    return UnitR
def text():
    import joint207;s,F=joint207.text()
    for a,b in(("state207 as S158,joint207 as D158","state285 as S158,joint285 as D158"),("S158.starts(SPEC['k0']);","assert set(SPEC.get('k0',[8]))=={8};S158.starts([8]*768);"),
        (",_a[5],SPEC['k0'])",",_a[5])"),("for w,K,g in e.get('v',[]) for h in g}|{(h,8,int(k)) for h,k in enumerate(SPEC['k0'])}","for w,_r,g in e.get('w',[]) for h in g for K in(8,)}|{(h,8,8) for h in range(768)}"),
        ("plen[r],rows[r]['meta']['tab']) if j[r]=='Tab'","plen[r],rows[r]['meta']['tab'],rows[r]['meta'].get('by285') or SPEC['by']) if j[r]=='Tab'"),
        ("\" bit, K \"","\" bit, key rows \""),("relative squared error median {np.median(e):.5f}',flush=True)\n        return e","relative squared change of the matrix, dropped rows and rounding, median {np.median(e):.5f}',flush=True)\n        return e"),
        ("print('[j207] arm V: K = 8 as arm X, state constants'","print('[j285] state heads over (bits, key rows kept); bytes by',SPEC['by'],', a row by its own rule where meta.by285 names one: BOOKKEEPING, the stores hold full heads; state constants'")): assert s.count(a)==1,('joint285: the text has changed',s.count(a),a[:90]);s=s.replace(a,b)
    return s,F
