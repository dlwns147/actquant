"""build139u.py: writes joint139u.py from joint134.py and joint139us.py from joint138.py (hashes pinned, both only read) by exact replacements, so that all that is new can be read here and in two139u.py"""
import hashlib,os
H=os.path.dirname(os.path.abspath(__file__))
class F:
    def __init__(s,n,pin): s.t=open(os.path.join(H,n)).read();h=hashlib.md5(s.t.encode()).hexdigest();assert h==pin,(n,'was edited',h)
    def rep(s,a,b,n=1): assert s.t.count(a)==n,(s.t.count(a),a);s.t=s.t.replace(a,b)
    def doc(s,d): s.t=d+s.t[s.t.index('import os,sys,json'):]
    def out(s,n): open(os.path.join(H,n),'w').write(s.t);print(n,hashlib.md5(s.t.encode()).hexdigest())
D='WRITTEN BY build139u.py, do not edit. '
PLANS="(('E32','P124_E32'),('DB7','P103_DB7'),('HX1017','HX1017_u2'),('HX1017','P103_HX1017'))"
MAIN="S['mode']=='gen' and (S['plan'],S['cmp'])==('U8','U8u') and C.NAME=='U8u' and (S['plan2'],S['cmp2']) in "+PLANS+" and os.path.basename(os.environ['E194_PLANB'])==S['plan2']+'.pt' and os.environ['E194_CMPB']==S['cmp2'] and all(x['sched']==[[1,['rsr']]] and x['meta']['j'] in('LzU','LzO') for x in rows)"
# ------------------------------------------------ KV code of steps 132, 139 (a)
f=F('joint134.py','cb2a6d4ba8fc589afaa56d12531b6cb4')
f.doc('"""joint139u.py: '+D+"""= joint134.py (mode 'gen', KV 3 bit, oldest block to 2 bit in the 3-bit layout) with the rules LzO and
  LzU  as LzK, but the state's first stage is 8 bit in every head + FP8 queue + compensation from the first prompt token (two139u.py), charged spec 'ub' bytes, not the exact FP16 state. KV: 3 bit, oldest block to 2 bit when a new one does not fit; when all blocks are at 2 bit and nothing fits, the stored 8-bit state is converted once to plan2 and the freed bytes take new blocks at 3 bit
Spec: plan U8, cmp U8u, ub; plan2, cmp2, pb = the end plan. usage: joint139u.py --spec S --out O | joint139u.py cpu139u (needs specs/s139u.json)\"\"\"
""")
f.rep("CPUT=sys.argv[1:]==['cpu107']","CPUT=sys.argv[1:]==['cpu139u']")
f.rep("if CPUT: sys.argv=sys.argv[:1];os.environ['E93_MF']='6'","if CPUT: sys.argv=sys.argv[:1]+['--spec','/SSD/actquant_rloop/E-0191/specs/s139u.json'];os.environ['E93_MF']='6'")
f.rep("import replay104 as R\n","import replay104 as R,two139u as V2\n")
f.rep("XB,WIN,B3,B2=25165824,","_S=json.load(open(sys.argv[sys.argv.index('--spec')+1]));XB,WIN,B3,B2=_S['ub'],");f.rep("PB=json.load(open(sys.argv[sys.argv.index('--spec')+1]))['pb']","PB=_S['pb']")
f.rep("half=lambda j:j[0] in'LW' and j not in PLAN      # rows whose precise state is FP16","half=lambda j:False      # no exact state in this driver")
f.rep("R.inst0();R.ls126.step_ls=R.step104 if rep else C.step_cmp;","assert not rep;V2.install0(rows);")
f.rep("a in('E','St','LzS','LzK') or a=='LzO' and not rep or a[0]=='W' and a[-1]=='h' and rep for a in j","a in('LzO','LzU') for a in j")
f.rep("T.ex=[a not in PLAN for a in j]","T.ex=[False]*N")
f.rep("if cx: rnd(sl.state['S'],r);e=R.narrow(s.state_store,sl.state['S'],r);T.err[r]=e;ap0(s,sl,[(r,['rsr'])],None,None);print(","if cx: T.err[r]=V2.convert(s,sl,r,ap0);print(")
f.rep("all(int(d['mode'][r])==(0 if L.x else 2) for d in sl.state['S'].values())","V2.okmode(sl,r,L.x)")
f.rep("bits=[int(b) for q in range(24) for b in eng.state_store.lay[q].bits];assert sum(map(HB,bits))+8*264*768+96==(6997856 if json.load(open(sys.argv[sys.argv.index(\"--spec\")+1]))[\"plan\"]==\"I7\" else PB),'plan bytes'","assert V2.nbytes(eng.state_store.lay)==XB and V2.nbytes(V2.W.L)==PB,('plan bytes',V2.nbytes(eng.state_store.lay),V2.nbytes(V2.W.L))")
f.rep("w=torch.stack([C.CS[q][1][...,0] for q in range(24)],1).cpu().numpy();ke=","bad+=V2.finish(out,np.array(p),la,np.array([-1 if L[r].sx is None else L[r].sx for r in range(N)]));ke=")
f.rep("        n=0 if sx[r]<0 else la[r]-sx[r]\n        if not (w[r]==n).all(): bad.append(('codec writes',rows[r]['rid'],n,w[r].min(),w[r].max()))\n","")
f.rep("j[r] in('St','LzS','LzK','LzO')","j[r] in('LzU','LzO')")
i=f.t.index("assert C.NAME==S['cmp']==");k=f.t.index("(C.NAME,BN.EI.MF)",i);f.t=f.t[:i]+"assert "+MAIN+" and BN.EI.MF==len(rows),"+f.t[k:]
i,k=f.t.index("# ---------------------------------------------------------------- CPU test"),f.t.index("if __name__=='__main__'");f.t=f.t[:i]+"if __name__=='__main__':\n    if CPUT: import cpu139u;cpu139u.old(sys.modules['__main__'])\n    else: main()\n"
f.out('joint139u.py')
# ------------------------------------------------ signed 2-bit KV code of step 115
f=F('joint138.py','5d2a1766d66a0723033051f2f220f150')
f.doc('"""joint139us.py: '+D+"""= joint138.py (signed 2-bit KV code of arm AL) with the rules LzO and
  LzU  KV as LzO; state first at 8 bit in every head + FP8 queue + compensation (two139u.py), charged spec 'ub'; converted once to plan2 when every stored block is at 2 bit and a new one does not fit
usage: joint139us.py --spec S --out O | joint139us.py cpu139us (needs specs/s139us.json)\"\"\"
""")
f.rep("CPUT=sys.argv[1:2]!=[] and sys.argv[1][:6]=='cpu138';CPS='s138'+sys.argv[1][6:] if CPUT else ''","CPUT=sys.argv[1:]==['cpu139us'];CPS='s139us'")
f.rep("import replay104 as R\n","import replay104 as R,two139u as V2\n")
f.rep("XB,XF=SPEC.get('xb',25165824),50331648;assert XB==25165824 or SPEC.get('smoke');","XB,XF=SPEC['ub'],50331648;")
f.rep("ARMS=('SPs','LzO','LzD','LzJ','PMK')","ARMS=('LzO','LzU')");f.rep("s.x=j=='LzJ'","s.x=j=='LzU'")
f.rep("R.inst0();R.ls126.step_ls=C.step_cmp;","V2.install0(rows);")
i=f.t.index("                for d in sl.state['S'].values(): d['f32'][r]=d['f32'][r].half().float()\n");k=f.t.index("print(f'[j107] row {r}",i);f.t=f.t[:i]+"                e=T.err[r]=V2.convert(s,sl,r,ap0);"+f.t[k:]
f.rep("hf=[r for r in range(N) if J.led[r].x and sl.items[r] is not None]","hf=[]      # no exact state")
f.rep("all(int(d['mode'][r])==(0 if ex[r] or L.x else 2) for d in sl.state['S'].values())","V2.okmode(sl,r,L.x)")
f.rep("HB=lambda b:b*2048+256+(1024 if b==2 else 256);bits=[int(b) for q in range(24) for b in eng.state_store.lay[q].bits];assert sum(map(HB,bits))+8*264*768+96==(6997856 if SPEC['plan']=='I7' else PB),'plan bytes'","assert V2.nbytes(eng.state_store.lay)==XB and V2.nbytes(V2.W.L)==PB,('plan bytes',V2.nbytes(eng.state_store.lay),V2.nbytes(V2.W.L))")
f.rep("w=torch.stack([C.CS[q][1][...,0] for q in range(24)],1).cpu().numpy();ks=","ks=")
f.rep("if j[r]=='LzJ' else p[r] for r in range(N)])\n","if j[r]=='LzU' else p[r] for r in range(N)]);bad+=V2.finish(out,np.array(p),la,np.array([-1 if l.sx is None else l.sx for l in L]))\n")
f.rep("        n=0 if J.ex[r] or sx[r]<0 else la[r]-sx[r]\n        if not (w[r]==n).all(): bad.append(('codec writes',rows[r]['rid'],n,w[r].min(),w[r].max()))\n","")
f.rep("; state FP16 ({XB} B) at the start","; state 8 bit + queue ({XB} B) at the start");f.rep("if a=='LzJ' else '')+(f'; PM-KVQ","if a=='LzU' else '')+(f'; PM-KVQ")
i=f.t.index("assert S['mode']=='gen' and C.NAME==S['cmp'] and");k=f.t.index("(C.NAME,BN.EI.MF)",i);f.t=f.t[:i]+"assert "+MAIN+" and CVT=='slope' and BN.EI.MF==len(rows),"+f.t[k:]
i=f.t.index("    if all(x['meta'].get('x') for x in rows)");k=f.t.index("    finish(out)\n",i);f.t=f.t[:i]+"    BN.main()\n"+f.t[k:]
i,k=f.t.index("def cpu():"),f.t.index("if __name__=='__main__'");f.t=f.t[:i]+"if __name__=='__main__':\n    if CPUT: import cpu139u;cpu139u.signed(sys.modules['__main__'])\n    else: main()\n"
f.out('joint139us.py')
