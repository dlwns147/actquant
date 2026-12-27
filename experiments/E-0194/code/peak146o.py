"""peak146o.py = peak146n.py (text read at run time, hash pinned, not edited) with three repairs after r1926:
1. The engine (br185.fin) drops the row at its end: sl.done.pop(0), lens 0, items None. The reads at the end use the packed length kept after every step (Z.dn), not sl.done.
2. OUT.raw146.json (steps, names, events, checks, differences by width, conversion error AND content of every head) is on disk before any check or report: every 1,024 tokens, when the loop ends or dies ('run'), after the reads at the end ('reads'). A fault in those reads is a FAIL that is told, the report still comes. read146o.py finishes from this file without a GPU.
3. Conversion: squared norm of every head's state beside its relative error.   Rest, outputs and environment as peak146n.py.   peak146o.py cpu146"""
import os,sys,hashlib
C_=os.path.dirname(os.path.abspath(__file__))
def src():
    s=open(os.path.join(C_,'peak146n.py')).read();h=hashlib.md5(s.encode()).hexdigest();assert h=='acf533b035c39f67c49923497b349a17',('peak146n.py has changed',h);n=dict(__name__='x',__file__=os.path.join(C_,'peak146n.py'));exec(s[:s.index("if __name__!='__main__'")],n);return n
def text_o():
    s=src()['text_n']()
    for a,b,c in(("    C.finish(out);endreads();nn=report(out);","    raw(out,'run')\n    try: endreads()\n    except Exception as e: traceback.print_exc();Z.bad.append(('the reads at the end',repr(e)))\n    raw(out,'reads');C.finish(out);nn=report(out);",1),
        ("BN.main();finish(out)","Z.out=out\n    try: BN.main()\n    finally: Z.S and raw(out,'run')\n    finish(out)",1),
        ("E.append(((XB-XR)","Z.nr.append(XR.square().sum((1,2)).numpy());E.append(((XB-XR)",2),
        ("nb=int(Z.sl.done[0])//128;Q_={}","nb=Z.dn//128;Q_={}",1),
        ('nothing kept"""\n    i=Ly.li;d=Z.sl.done.get(0,0)','nothing kept"""\n    i=Ly.li;d=Z.sl.done.get(0,Z.dn)',1),
        ("def stepend(n): ","def stepend(n): Z.dn=int(Z.sl.done[0]);",1),
        ("    hist(len(Z.S)<3 or","    n%1024 or raw(Z.out,'run')\n    hist(len(Z.S)<3 or",1),
        ("def report(out):",RAW+"def report(out):",1),
        ("import cpu146n;cpu146n.go(","import cpu146o;cpu146o.go(",1)): assert s.count(a)==c,(s.count(a),a);s=s.replace(a,b)
    return s
RAW=r'''Z.dn=0;Z.nr=[];Z.out=None
def raw(out,stage):
    """everything the report needs, before the report"""
    x=SPEC['rows'][0];d=dict(stage=stage,rid=x['rid'],group=x['group'],own=x['meta'].get('own'),j=Z.j,both=Z.both,M=Z.M,plen=Z.p,end=Z.end,last=Z.last,sx=Z.L.sx,log=Z.L.log,base=Z.base,base_r=Z.base_r,prompt=Z.prom,fixed=Z.fixed,events=Z.ev,checks=Z.tl,read_rel=Z.rd,unit=UNIT,blk=BLK,keep=KEEP,had=Z.had,gpu=torch.cuda.get_device_name() if cu else 'cpu',torch=torch.__version__,bad=[str(b) for b in Z.bad],
        S=Z.S,nm=[[int(k),v] for k,v in Z.nm.items()],gd=Z.gd,err=None if Z.err is None else Z.err.tolist(),content=[v.tolist() for v in Z.nr],bits=None if Z.err is None else np.asarray(Z.bits).tolist());f=out+'.raw146.json';json.dump(d,open(f+'.tmp','w'));os.replace(f+'.tmp',f)
'''
if __name__!='__main__': raise ImportError('a program, not a module')
_t=text_o();exec(compile(_t,'peak146o(peak146n(peak146.py))','exec'),globals())
