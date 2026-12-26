"""build197b.py: as build197.py, but writes joint197b.py, where meta.pre = leading prompt blocks at 3 bit in the PROMPT'S OWN ATTENTION only, apart from what is stored (partner p5; without the key = joint197.py). Original text: writes joint197.py from the lead's E-0194/code/joint115c.py (hash pinned) by exact replacements, so that what is new can be read here.
Rule SPb (static, by block): row key blk = [lo, hi): stored blocks lo .. hi-1 (all 8 layers, K and V) 3-bit KIVI for the whole text, every other block signed 2 bit from the first token. Only two forms: prefix lo = 0, hi = p ; end lo = q >= blocks of the prompt, hi = inf.
Both arenas are sets of blocks for the attention (RoPE is in the stored keys), so only the place of a block changes:
 prefix: 3-bit arena slots 0 .. p-1 = blocks 0 .. p-1, where the engine writes them anyway; signed arena slot s = block p + s; the engine's 3-bit copy of a later block lies behind slot p and is never read (done - a2 = 128 p)
 end:    a = min(blocks, q) leading signed blocks, then 3 bit: storage of LzO with a fixed border, no block ever rewritten"""
import hashlib, os
H = os.path.dirname(os.path.abspath(__file__)); S = os.path.join(H, '..', '..', 'E-0194', 'code', 'joint115c.py'); s = open(S).read(); PIN = '0adb7343b87a9f1e'
assert hashlib.sha256(s.encode()).hexdigest()[:16] == PIN, hashlib.sha256(s.encode()).hexdigest()[:16]
def rep(a, b, n=1):
    global s
    assert s.count(a) == n, (s.count(a), a); s = s.replace(a, b)
s = '"""joint197b.py: WRITTEN BY build197b.py, do not edit. Rule SPb added to joint115c.py; text below = joint115c.py"""\n' + s[s.index('import os,sys,json'):]
rep("D0=os.path.dirname(os.path.abspath(__file__));", "D0=os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),'E-0194','code');OWN=os.path.dirname(os.path.abspath(__file__));")
rep("!=D0]", "not in(D0,OWN)]")
rep("ARMS=('SPs','LzO','SPl')", "ARMS=('SPs','LzO','SPl','SPb')")
# ledger
rep("def __init__(s,j,nb,M,L=0): s.j,s.M,s.L=j,M,L;", "def __init__(s,j,nb,M,L=0,B=None):\n        s.j,s.M,s.L=j,M,L;s.B=B;assert (B is None)==(j!='SPb')\n        if B: s.two=True;s.b=[3 if B[0]<=q<B[1] else 2 for q in range(nb)];s.a=s.b.count(2);s.off=B[1] if B[0]==0 else 0;s.first=None;s.mx=s.now();assert B[0]==0 or nb<=B[0];return\n        s.off=0;")
rep("    def add(s,k,n):\n", "    def add(s,k,n):\n        if s.B:\n            s.b+=[3 if s.B[0]<=q<s.B[1] else 2 for q in range(len(s.b),len(s.b)+k)];s.a=s.b.count(2)\n            if s.a and s.first is None: s.first=n\n            return\n")
# signed arena: block b lies in slot b - off (prefix); key and code go by the block's own number
rep("def write(att,r,role,b,X,chk,what):", "def write(att,r,role,b,X,chk,what,off=0):")
rep("for z,i in enumerate(att): oput(i,r,role,b,Y[z]", "for z,i in enumerate(att): oput(i,r,role,b-off,Y[z]")
rep("oget(i,r,role,b+q,b+q+1)[None] for i in att", "oget(i,r,role,b-off+q,b-off+q+1)[None] for i in att")
# prompt
rep("        assert w==3 and not J.led;write([s.li],r,role,0,X[None],CHK or r==0,'prompt')", "        o=pre(r);assert w==3 and not J.led\n        if o: pa0(s,r,role,w,Tc,X)\n        if X.shape[1]>128*o: write([s.li],r,role,o,X[None][:,:,128*o:],CHK or r==0,'prompt',o)")
rep("def sdpa(prev):", "def pre(r): m=J.rows[r].get('meta',{});B=m.get('blk') if m.get('j')=='SPb' else None;return B[1] if B and B[0]==0 else 0\ndef sdpa(prev):")
rep("y=enc(X.reshape(H,n,128,D).transpose(0,1),role,[key(r,li,role,b) for b in range(n)]).transpose(0,1).flatten(1,2);J.sg+=1;", "y=enc(X.reshape(H,n,128,D).transpose(0,1),role,[key(r,li,role,b) for b in range(n)]).transpose(0,1).flatten(1,2);J.sg+=1;c=min(J.rows[r].get('meta',{}).get('pre',pre(r)),n)\n            if c: t=lambda z:(z.transpose(1,2) if role=='K' else z).contiguous();y=torch.cat([t(f[1](*f[0](t(X[:,:128*c]),3),3)).to(y.dtype),y[:,128*c:]],1)\n            ")
rep("two=[a=='SPs' or a=='SPl' and l<8 for", "two=[a in('SPs','SPb') or a=='SPl' and l<8 for")
# new blocks
rep("if L.a>a0<n0: lower(", "if L.a>a0<n0 and not L.B: lower(")
rep("            k=max(a0,n0)\n            if a1>k:\n                p=torch.arange(k*128,a1*128,device=s.dev)%EF.W", "            o=J.led[r].off;k=max(a0+o,n0);e1=n1 if o else a1\n            if a1 and e1>k:\n                p=torch.arange(k*128,e1*128,device=s.dev)%EF.W")
rep("CHK or r==0,'window')\n            if a1<n1 and a1: pack3", "CHK or r==0,'window',o)\n            if a1<n1 and a1 and not o: pack3")
rep("Row(j[r],sl.done[r]//128,M[r],J.L[r])", "Row(j[r],sl.done[r]//128,M[r],J.L[r],rows[r]['meta'].get('blk') if j[r]=='SPb' else None)")
# CPU test on our own smoke spec
rep("os.path.join(R.SD,'s115c.json')", "'/SSD/actquant_rloop/E-0197/specs/s197.json'")
rep("import mk115c as MK;ran=0", "sys.path.insert(0,OWN);import mk115c as MK;ran=0")
rep("q=np.load(out+'.j107.npz');import mk115c as MK", "q=np.load(out+'.j107.npz');import mk197 as MK")
open(os.path.join(H, 'joint197b.py'), 'w').write(s); print('joint197b.py', hashlib.sha256(s.encode()).hexdigest()[:16])
