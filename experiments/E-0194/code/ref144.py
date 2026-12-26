"""ref144.py --spec specs/s144r.json --out O (smoke reference of step 144): E-0198/code/joint140h.py (arm H's driver, read at run time, not edited) with a state plan of other size than the ledger charges and the prompt scale ph, both as in joint142.py. ONE store: U8 + U8h throughout"""
import os,sys
H=os.path.dirname(os.path.abspath(__file__));F=os.path.normpath(os.path.join(H,'..','..','E-0198','code','joint140h.py'));s=open(F).read();q=open(os.path.join(H,'joint142.py')).read()
def rep(a,b):
    global s
    assert s.count(a)==1,(s.count(a),a);s=s.replace(a,b)
rep("def install(rows):",q[q.index('def phook('):q.index('def install(rows):')]+"def install(rows):")
rep("==(6997856 if SPEC['plan']=='I7' else PB),'plan bytes'","==SPEC['real'],'plan bytes'")
rep("pf,st=eng.prefill,eng.step\n","pf,st=eng.prefill,eng.step;phook(eng.state_store.base,C.Z['ph'],dev,N)\n")
rep("J.cur=r if j[r]=='SPs' else None;","J.cur=None;J.pr=r;");rep("finally: J.cur=None;","finally: J.pr=None;")
i=s.index("def finish(out):\n")+len("def finish(out):\n");s=s[:i]+"    u=J.pl.cpu().numpy();np.savez(out+'.ph.npz',s=u);(u[...,1]>0).all() or J.bad.append('a prompt encode was not seen')\n"+s[i:]
a=s.index("C.NAME==S['cmp'] and");b=s.index("(C.NAME,BN.EI.MF)",a);s=s[:a]+"(C.NAME,S['cmp'],S['plan'])==('U8h','U8h','U8') and all(x['meta']['j']=='HKs' for x in rows) and BN.EI.MF==len(rows) and CVT=='slope',"+s[b:]
if os.environ.get('REF144')=='text': sys.exit(compile(s,F,'exec') and None)
exec(compile(s,F,'exec'),dict(globals(),__file__=F,__name__='__main__'))
