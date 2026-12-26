"""build141.py: writes joint141.py from joint139us.py and two141u.py = two139u.py (both only read, hashes pinned), by exact replacements; what is new is here and in tap141.py"""
import hashlib,os
H=os.path.dirname(os.path.abspath(__file__));rd=lambda n,pin:(lambda t:(t,[None][hashlib.md5(t.encode()).hexdigest()!=pin])[0])(open(os.path.join(H,n)).read())
t=rd('two139u.py','da850d884bc3c39dedfc059cd1ccbd0a');open(os.path.join(H,'two141u.py'),'w').write('# two141u.py: WRITTEN BY build141.py = two139u.py, unchanged\n'+t);t=rd('joint139us.py','202c8083c953593ad3fcfa7062959acf')
def rep(a,b,n=1):
    global t;assert t.count(a)==n,(t.count(a),a);t=t.replace(a,b)
t='''"""joint141.py: WRITTEN BY build141.py, do not edit. = joint139us.py (state 8 bit + queue + compensation in the first store, end plan in the second, signed 2-bit KV code in its own arena) as a REPLAY of fixed texts with forks at fixed tokens; no cap
Rows of one text, one batch = one end plan (SL, FA or NP: 256 heads at 3 bit, the others at 8):
  E   exact FP32 state, KV 3 bit     U   8 bit all along, KV 3 bit: the KL reference
  S<s>  as U; after s cached tokens the stored 8-bit codes are converted once to the end plan and written by its codec: token s is the first read under it     S0  the end plan from the first prompt token
  K<s>  as U; when s tokens are cached the oldest m blocks go 3 -> signed 2 bit; later blocks 3 bit     K0  blocks 0 .. m - 1 at signed 2 bit from their first storing (exact window -> code)
  C<s>  as K<s>, but the m blocks after a prefix of `pre` blocks, which stays at 3 bit
OUT.r141.npz: tap141.py. usage: joint141.py --spec S --out O | joint141.py cpu141 (needs specs/c141.json)"""
'''+t[t.index('import os,sys,json'):]
rep("CPUT=sys.argv[1:]==['cpu139us'];CPS='s139us'","CPUT=sys.argv[1:]==['cpu141'];CPS='c141'");rep("import replay104 as R,two139u as V2\n","import replay104 as R,two141u as V2,tap141 as TP\n")
rep("os.environ['E93_MF']='6'","os.environ['E93_MF']='10'")
rep("# ---------------------------------------------------------------- code\n",'''NB,PRE=SPEC['m'],SPEC['pre']
class Fork(Row):
    """x = state in the first store; a = leading 2-bit blocks"""
    def __init__(s,j,nb,M,p=0,pmk=None): Row.__init__(s,'LzO',nb,M,p);assert nb==0,'a block inside a prompt';s.j=j;s.at=int(j[1:]) if j[0] in 'SKC' else None;s.m0=PRE*(j[0]=='C');s.x=j!='S0';s.mx=s.now()
    def add(s,k,n):
        s.b+=[3]*k
        if s.j[0]=='S' and s.at and n==s.at: s.x=False;s.sx=n
        if s.j[0]=='K' and n>=s.at:
            while s.a<min(NB,len(s.b)): s.b[s.a]=2;s.slot.append(s.a);s.a+=1
        if s.j[0]=='C' and n==s.at: assert s.m0+NB<=len(s.b)-k,'a block to be lowered is not stored yet';s.a=NB;s.slot=list(range(s.m0,s.m0+NB));s.b[s.m0:s.m0+NB]=[2]*NB
        if s.a and s.first is None: s.first=n
        return []
# ---------------------------------------------------------------- code
''')
rep("    V2.install0(rows);b0","    V2.install0(rows);V2.U.lz=[x['meta']['j']!='S0' for x in rows];TP.install(rows,R);b0");rep("assert set(j)<=set(ARMS) and all(","assert all(")
# lowered blocks after a prefix: read at their number, stored from place 0; the 3-bit arena keeps the prefix in front
rep("def lower(s,sl,r,a0,a1,off,chk):","def lower(s,sl,r,a0,a1,off,chk,m=0):");rep("oput(i,r,role,a0,Y[q*n:q*n+n]","oput(i,r,role,a0-m,Y[q*n:q*n+n]");rep("oget(i,r,role,a0+q,a0+q+1)[None] for i in s.att","oget(i,r,role,a0-m+q,a0-m+q+1)[None] for i in s.att")
rep("lower(s,sl,r,a0,min(L.a,n0),a0,CHK or r==0)","lower(s,sl,r,L.m0+a0,L.m0+min(L.a,n0),a0,CHK or r==0,L.m0)");rep("pack3(s,sl,r,n0,n1,a0,a1,CHK)","pack3(s,sl,r,n0,n1,a0,a1,CHK,L.m0)")
rep("def pack3(s,sl,r,n0,n1,a0,a1,chk):","def pack3(s,sl,r,n0,n1,a0,a1,chk,p0=0):");rep("((a1-a0,n0-a0,0),(max(n0,a1),n1,max(n0,a1)-a1))","((p0+a1-a0,n0-a0,p0),(max(n0,p0+a1),n1,max(n0,p0+a1)-a1))")
rep("view(Ly,r,role,a1-a0,n0-a0)] if chk and n0>a1 else None","view(Ly,r,role,p0+a1-a0,n0-a0)] if chk and n0>p0+a1 else None;keep=[u.clone() for u in view(Ly,r,role,0,min(p0,n0))] if chk and p0 else None");rep("zip(old,view(Ly,r,role,0,n0-a1))","zip(old,view(Ly,r,role,p0,n0-a1))")
rep("            if old:\n                ok=all(torch.equal(u,v) for u,v in zip(old","            if keep: ok=all(torch.equal(u,v) for u,v in zip(keep,view(Ly,r,role,0,min(p0,n0))));tally('protected 3-bit blocks after the move = before, bytes',0,ok);ok or J.bad.append(('protected bytes moved',r,i,role,n1))\n            if old:\n                ok=all(torch.equal(u,v) for u,v in zip(old")
rep("J.T2=P.up(128*max(tgt(end),1),1024)","J.T2=P.up(128*NB,1024)")
rep("L=J.led[r]=Row(j[r]","L=J.led[r]=Fork(j[r]")
rep("J.nst+=1;return st(sl,toks,m)","J.nst+=1;return TP.after(sl,st,toks,m)")
rep("sx=np.array([(L[r].sx or -1) if j[r]=='LzU' else p[r] for r in range(N)]);bad+=V2.finish(out,np.array(p),la,","sx=np.array([p[r] if j[r]=='S0' else L[r].sx or -1 for r in range(N)]);bad+=V2.finish(out,np.array([la[r] if j[r]=='E' else p[r] for r in range(N)]),la,")
rep("if a=='LzU' else '')+(f'; PM-KVQ","if a[0]=='S' and a!='S0' else '')+(f'; PM-KVQ")
rep("T.eng=eng;dev=eng.dev;A=","T.eng=eng;dev=eng.dev;TP.alloc(dev,N);A=")
rep("    np.savez_compressed(out+'.j107.npz'","    bad+=TP.finish(out,rows,L,V2.W,NB,NB*(B3-B2),XB-PB)\n    np.savez_compressed(out+'.j107.npz'")
i=t.index("assert S['mode']=='gen' and");k=t.index("(C.NAME,BN.EI.MF)",i);t=t[:i]+"assert S['mode']=='replay' and (S['plan'],S['cmp'])==('U8','U8u') and C.NAME=='U8u' and os.path.basename(os.environ['E194_PLANB'])==S['plan2']+'.pt' and os.environ['E194_CMPB']==S['cmp2'] and all(x['sched']==[[1,['exact' if x['meta']['j']=='E' else 'rsr']]] and bool(x['meta'].get('x'))==(x['meta']['j']=='E') for x in rows) and CVT=='slope' and BN.EI.MF==len(rows),"+t[k:]
rep("    if CPUT: import cpu139u;cpu139u.signed(sys.modules['__main__'])","    if CPUT: import cpu141;cpu141.go(sys.modules['__main__'])")
open(os.path.join(H,'joint141.py'),'w').write(t);print('joint141.py',hashlib.md5(t.encode()).hexdigest())
