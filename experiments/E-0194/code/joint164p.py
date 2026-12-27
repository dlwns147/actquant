"""joint164p.py (step 164): joint164.py, or a driver made from it (its own __main__ block, read at run time, not edited) with the packed KV store of pkv164.py in place of the BF16 arena.
usage: [PKV164=1|0] joint164p.py --base joint164.py <the arguments of that driver>      PKV164=0: that driver as it is (only the memory line is added)
Prints '[p163]': peak and present memory from the moment the decode slice is made (the load of the model, 14.7 GiB, is told apart), steps, wall. OUT.p163.json"""
import os,sys,json
if sys.argv[-1]=='cpu164':      # its CPU test on spec c164p (c164 without the row that lowers single blocks, cpu164p.py spec)
    import types;_m=types.ModuleType('cpu164');_c=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'cpu164.py')).read()
    for _x,_y in (("/c164.jsonl'","/c164p.jsonl'"),("MK4.check('c164');","MK4.check('c164p');"),("MK4.same('c164');",""),("as161.loss('c164',\"","as161.loss('c164p',\"")): assert _c.count(_x)==1,(_x,_c.count(_x));_c=_c.replace(_x,_y)
    _c=_c.replace("MK4.live('c164');",'')      # same: needs the block row; live: joint164.py's own test of generated answers on c164
    _m.__file__=os.path.join(os.path.dirname(os.path.abspath(__file__)),'cpu164.py');exec(compile(_c,'cpu164.py','exec'),_m.__dict__);sys.modules['cpu164']=_m
_i=sys.argv.index('--base');_b=sys.argv[_i+1];del sys.argv[_i:_i+2];_d=os.path.dirname(os.path.abspath(__file__));_p=os.path.join(_d,_b);_s=open(_p).read();_a=next((a for a in('text()','text(RF.driver)') if _s.count(f'_t,__file__={a};')==1),None);assert _a,(_b,'has no text() block')      # the second: refill162.py
def _ad(x):
    import pkv164;t,f=x;t=t.replace("CPS='c164'","CPS='c164p'");t=pkv164.adapt(t) if pkv164.on() else t;a="    BN.main()\n    finish(out)\n";assert t.count(a)==1;return t.replace(a,"    import joint163m;joint163m.start()\n    BN.main()\n    joint163m.end(out,J)\n    finish(out)\n"),f
__file__=_p;exec(compile(_s.replace(f'_t,__file__={_a};',f'_t,__file__=_ad({_a});'),_b,'exec'),globals())
