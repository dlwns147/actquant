"""joint163.py (step 163): any driver of the joint144 family (its own __main__ block, read at run time, not edited) with the packed KV store of pkv163.py in place of the BF16 arena.
usage: [PKV163=1|0] joint163.py --base joint159.py <the arguments of that driver> (slot refill: --base refill162.py --driver joint159 ..)      PKV163=0: that driver as it is (only the memory line is added)
Prints '[p163]': peak and present memory from the moment the decode slice is made (the load of the model, 14.7 GiB, is told apart), steps, wall. OUT.p163.json"""
import os,sys,json
_i=sys.argv.index('--base');_b=sys.argv[_i+1];del sys.argv[_i:_i+2];_d=os.path.dirname(os.path.abspath(__file__));_p=os.path.join(_d,_b);_s=open(_p).read();_a=next((a for a in('text()','text(RF.driver)') if _s.count(f'_t,__file__={a};')==1),None);assert _a,(_b,'has no text() block')      # the second: refill162.py
def _ad(x):
    import pkv163;t,f=x;t=pkv163.adapt(t) if pkv163.on() else t;a="    BN.main()\n    finish(out)\n";assert t.count(a)==1;return t.replace(a,"    import joint163m;joint163m.start()\n    BN.main()\n    joint163m.end(out,J)\n    finish(out)\n"),f
__file__=_p;exec(compile(_s.replace(f'_t,__file__={_a};',f'_t,__file__=_ad({_a});'),_b,'exec'),globals())
if os.environ.get('P163_KV') and 'cpu159' in sys.modules:      # CPU test: what cpu163.sh glue compares
    import shutil;d=os.environ['P163_KV'];json.dump({f'{r},{b}':int(c) for (r,b),c in sys.modules['cpu159'].KV.items()},open(d+'/kv.json','w'));shutil.copy(sys.modules['mk159'].E+'c159.jsonl.j107.npz',d)
