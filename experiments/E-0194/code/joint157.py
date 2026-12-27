"""joint157.py (step 157a): whole memory schedules on FIXED texts, all schedules of a text and its reference R in one batch; KL(R || schedule) at every token (tap157.py -> OUT.r157.npz).
Text of the driver = joint148.py's text of joint144.py (read at run time, hash pinned there, neither is edited) + the kind of joint152.py + three kinds:
  SPs  (arm S)   static signed 2-bit KV, HX1017 state: the paths of joint138.py that joint144.py still holds; only the prompt's codec switch is put back
  HkC  (arm JC)  KV and charged bytes of arm K (HKs); the state stays at U8 + U8h for good and is NOT charged (step 150a, there ref144.py). Real bytes = ledger + 7,600,384
  HkR  (arm R)   U8 + U8h for good, every KV block at 4 bit; the limit is out of reach
The others: HKs = K, HjS = JS, HjK = JK, HjI = JI, HjL = JL, as in the drivers that gave the accuracies
usage: joint157.py --spec S --out O | joint157.py --as DRIVER --spec S --out O (joint144.py joint148.py joint152.py joint138.py ref144.py as they are, with the same records, for the smoke) | joint157.py cpu157 (needs specs/c157.json)"""
import os,sys
HERE=os.path.dirname(os.path.abspath(__file__))
def text():
    import joint148,joint152
    s,F=joint148.text();jl="if s.x and (s.j=='HjS' or 4 not in s.b and (s.j!='HjL' or 3 not in s.b)): s.x=False";assert joint152.text()[0].count(jl)==1,'joint152.py has another rule for JL'
    for a,b in(("CPUT=sys.argv[1:]==['cpu148'];CPS='s148'","CPUT=sys.argv[1:]==['cpu157'];CPS='c157'"),("ARMS=HK=('HKs','HjS','HjK','HjI');JT=('HjS','HjK','HjI');","HK=('HKs','HjS','HjK','HjI','HjL','HkC','HkR');ARMS=('SPs',)+HK;JT=HK[1:];"),("os.environ['E93_MF']='6'","os.environ['E93_MF']='9'"),
        ("if s.x and (s.j=='HjS' or 4 not in s.b): s.x=False",jl.replace("if s.x and (","if s.x and s.j not in('HkC','HkR') and (")),
        ("def now(s): return (XB if s.x else LS)+WIN+sum(HB(s.j,w)","def now(s): return (XB if s.x and s.j!='HkC' else LS)+WIN+sum(HB(s.j,w)"),
        ("J.cur=None;J.pr=r;J.sg=0;","J.cur=r if j[r]=='SPs' else None;J.pr=r;J.sg=0;"),("finally: J.pr=None;","finally: J.cur=None;J.pr=None;"),
        ("+[0]*5 if L.h else 0;J.nd[r,n]","+[0]*5 if L.h or L.j=='SPs' else 0;J.nd[r,n]"),("import cpu148;cpu148.go(","import cpu157;cpu157.go(")): assert s.count(a)==1,(s.count(a),a);s=s.replace(a,b)
    return s,F
def driver(n):
    """an old driver as it is -> text, path; run with its own names"""
    F=os.path.join(HERE,n)
    if n in('joint148.py','joint152.py'): return __import__(n[:-3]).text()
    assert n in('joint144.py','joint138.py','ref144.py'),n;s=open(F).read()
    if n=='ref144.py': a="exec(compile(s,F,'exec'),dict(globals(),__file__=F,__name__='__main__'))";assert s.count(a)==1;s=s.replace(a,"G157=dict(globals(),__file__=F,__name__='ref144');exec(compile(s,F,'exec'),G157)")
    return s,F
if __name__=='__main__':
    _as=None
    if '--as' in sys.argv: _i=sys.argv.index('--as');_as=sys.argv[_i+1];del sys.argv[_i:_i+2]
    _t,__file__=text() if _as is None else driver(_as);__name__='joint157'      # the driver's last block does not start by itself
    exec(compile(_t,f'joint157({_as or "joint144.py"})','exec'),globals());__name__='__main__';_g=globals().get('G157') or globals()
    import tap157;tap157.wrap(_g)
    if _as is None and CPUT: import cpu157;cpu157.go(sys.modules['__main__'])
    else: _g['main']();assert tap157.T.done
