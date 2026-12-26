"""build139.py: writes joint139.py from E-0197/code/joint197.py (the driver of PF, QF, QL; hash pinned, read only) by exact replacements, so that all that is new can be read here.
Rule LzP (step 139 b) = LzO with protected blocks: row key blk = [0, m]. Every block is written at 3 bit; when a new one does not fit under M, the oldest 3-bit block with index >= m goes to signed 2 bit by LzO's own conversion (lower(), slope one). Blocks 0 .. m-1 are never touched. m = 0 is LzO, statement by statement.
Places: 3-bit arena slots 0 .. m-1 = blocks 0 .. m-1, slot m + q = block m + a + q (a = number of 2-bit blocks); signed arena slot s = block m + s, as SPb's prefix form. The attention takes both arenas as sets (RoPE is in the stored keys), kernels unchanged.
If all blocks >= m at 2 bit do not make room: AssertionError 'does not fit' at the token where PF would first pass M (LzO's own stop; nothing over M is ever kept). mk139.py refuses such specs beforehand.
Beside: npz key 'rg' = [first, last + 1] of the 2-bit blocks at every token, all rules"""
import hashlib, os
H = os.path.dirname(os.path.abspath(__file__)); s = open(os.path.join(H, '..', '..', 'E-0197', 'code', 'joint197.py')).read(); PIN = 'd8dab6ade720a85d38bf504ac76e538d'
assert hashlib.md5(s.encode()).hexdigest() == PIN, 'joint197.py was edited'
def rep(a, b, n=1):
    global s
    assert s.count(a) == n, (s.count(a), a); s = s.replace(a, b)
s = '"""joint139.py: WRITTEN BY build139.py, do not edit. Rule LzP added to E-0197/code/joint197.py; text below = joint197.py"""\n' + s[s.index('import os,sys,json'):]
rep("ARMS=('SPs','LzO','SPl','SPb')", "ARMS=('SPs','LzO','SPl','SPb','LzP')")
# ledger
rep("s.B=B;assert (B is None)==(j!='SPb')\n", "s.m=0\n        if j=='LzP': s.m=B[1];assert B[0]==0<=s.m;B=None\n        s.B=B;assert (B is None)==(j!='SPb')\n")
rep("        s.off=0;assert 0<=L<=8", "        s.off=s.m;assert 0<=L<=8")      # off = block of slot 0 of the signed arena
rep("while s.j=='LzO' and s.now()>s.M: assert s.a<len(s.b),('does not fit',n,s.now(),s.M);s.b[s.a]=2;s.a+=1", "while s.j in('LzO','LzP') and s.now()>s.M: assert s.m+s.a<len(s.b),('does not fit',n,s.now(),s.M);s.b[s.m+s.a]=2;s.a+=1")
rep("    def add(s,k,n):\n", "    def rg(s):\n        i=[q for q,w in enumerate(s.b) if w==2];assert not i or i[-1]-i[0]+1==len(i);return (i[0],i[-1]+1) if i else (0,0)\n    def add(s,k,n):\n")
# 3 -> 2 bit: block a0 at 3-bit slot a0 - off, to signed slot a0 - m
rep("def lower(s,sl,r,a0,a1,off,chk):", "def lower(s,sl,r,a0,a1,off,chk,m=0):")
rep("oput(i,r,role,a0,Y[q*n:q*n+n]", "oput(i,r,role,a0-m,Y[q*n:q*n+n]")
rep("oget(i,r,role,a0+q,a0+q+1)[None]", "oget(i,r,role,a0-m+q,a0-m+q+1)[None]")
rep("if L.a>a0<n0 and not L.B: lower(s,sl,r,a0,min(L.a,n0),a0,CHK or r==0)", "if L.a>a0 and L.m+a0<n0 and not L.B: lower(s,sl,r,L.m+a0,min(L.m+L.a,n0),a0,CHK or r==0,L.m)")
# 3-bit arena: slots 0 .. m-1 stay
rep("def pack3(s,sl,r,n0,n1,a0,a1,chk):", "def pack3(s,sl,r,n0,n1,a0,a1,chk,p0=0):")
rep("((a1-a0,n0-a0,0),(max(n0,a1),n1,max(n0,a1)-a1))", "((p0+a1-a0,n0-a0,p0),(max(n0,p0+a1),n1,max(n0,p0+a1)-a1))")
rep("old=[u.clone() for u in view(Ly,r,role,a1-a0,n0-a0)] if chk and n0>a1 else None", "old=[u.clone() for u in view(Ly,r,role,p0+a1-a0,n0-a0)] if chk and n0>p0+a1 else None;keep=[u.clone() for u in view(Ly,r,role,0,min(p0,n0))] if chk and p0 else None")
rep("            if old:\n                ok=all(torch.equal(u,v) for u,v in zip(old,view(Ly,r,role,0,n0-a1)))", "            if keep: ok=all(torch.equal(u,v) for u,v in zip(keep,view(Ly,r,role,0,min(p0,n0))));tally('protected 3-bit blocks after the move = before, bytes',0,ok);ok or J.bad.append(('protected bytes moved',r,i,role,n1))\n            if old:\n                ok=all(torch.equal(u,v) for u,v in zip(old,view(Ly,r,role,p0,n0-a1)))")
rep("e1=n1 if o else a1\n", "e1=o+a1\n")      # SPb prefix: o + a1 = n1 whenever a1 > 0
rep("if a1<n1 and a1 and not o: pack3(s,sl,r,n0,n1,a0,a1,CHK)", "if a1 and (j[r]=='LzP' or not o) and o+a1<n1: pack3(s,sl,r,n0,n1,a0,a1,CHK,o)")
# ledger of the driver, range of the 2-bit blocks
rep("rows[r]['meta'].get('blk') if j[r]=='SPb' else None)", "rows[r]['meta'].get('blk') if j[r] in('SPb','LzP') else None)")
rep("J.n2l[r,:,n]=[L.al(z) for z in range(8)];J.last[r]=n", "J.n2l[r,:,n]=[L.al(z) for z in range(8)];J.rg[r,:,n]=L.rg();J.last[r]=n")
rep("J.n2l=np.zeros((N,8,end),np.int16);", "J.n2l=np.zeros((N,8,end),np.int16);J.rg=np.zeros((N,2,end),np.int16);")
rep("n2l=J.n2l,L=J.L", "n2l=J.n2l,rg=J.rg,L=J.L")
# CPU test on this step's own smoke spec; the caps there are small already
rep("'/SSD/actquant_rloop/E-0197/specs/s197.json'", "'/SSD/actquant_rloop/E-0191/specs/'+os.environ.get('CPU139','sCF')+'.json'")
rep("rows[5]['meta']=dict(rows[5]['meta'],M=PB+WIN+13*B2+100000);assert rows[5]['meta']['j']=='LzO';", "")
rep("import mk197 as MK\n", "import mk139 as MK\n")
rep("    base=data(g,1999);col=lambda r,n:base[:,(n*7+13*r)%1999]\n", """    base=data(g,1999);col=lambda r,n:base[:,(n*7+13*r)%1999];IDN=[0,0,0]
    def ident():
        \"\"\"which block lies in which slot, told by content: written apart from pack / lower / pack3\"\"\"
        for r,L in J.led.items():
            if sl.items[r] is None or L.B and L.B[0]: continue
            n1=len(L.b);W2=[b for b,w in enumerate(L.b) if w==2];W3=[b for b,w in enumerate(L.b) if w==3]
            for z,i in enumerate(att):
                for role,o in(('K',0),('V',5)):
                    X=lambda b:torch.stack([col(r+o,n+z) for n in range(b*128,b*128+128)],1);t=lambda x:(x.transpose(1,2) if role=='K' else x).contiguous();three=lambda b:t(Q.qunpack(*Q.qpack(t(X(b)),3),3))
                    for q,b in enumerate(W3): assert torch.equal(get3(lys[i],r,role,q,q+1),three(b)),('3-bit slot',r,i,role,q,b);IDN[0]+=1
                    for q,b in enumerate(W2):
                        g_,ks=oget(i,r,role,q,q+1),[key(r,i,role,b)];e=[float(rel(g_,enc(x[None],role,ks,f)[0])) for x,f in((three(b),slope1f),(X(b),None))];assert min(e)<.02,('signed slot',r,i,role,q,b,e);IDN[1+(e[1]<e[0])]+=1
""")
rep("        while any(sl.items):\n            e.step(sl,None,N)\n", "        k=0\n        while any(sl.items):\n            e.step(sl,None,N);k+=1\n            if k%397==0: ident()\n")
rep("print('[cpu] ALL PASS')", "print('[cpu] blocks told by content: 3-bit',IDN[0],', signed from the 3-bit values',IDN[1],', signed from the exact values',IDN[2]);assert min(IDN)>0;print('[cpu] ALL PASS')")
open(os.path.join(H, 'joint139.py'), 'w').write(s); print('joint139.py md5', hashlib.md5(s.encode()).hexdigest())
