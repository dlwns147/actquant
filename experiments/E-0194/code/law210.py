"""law210.py --spec S --out O (step 210) = brn12_191.py (the law of one write in the engine, by which arm X's constants were fitted, run194m.sh) with the dither at 3 bit: old kernels with d210.old, torch encodes and decodes with d210.torch3, br184q's read of a stored state knows it too. Run by run210l.sh"""
import os,sys,types,d210
X='/SSD/actquant_rloop/work/rloop/experiments/';sys.path[:0]=[X+'E-0191/code',X+'E-0190/code',X+'E-0190/codeq'];assert os.environ['E170_DM']=='1';d210.old()
P=next(p+'/br184q.py' for p in sys.path if os.path.exists(p+'/br184q.py'));s=open(P).read();a='        if b == 2: out[:, h] += d170._dec_codes(';assert s.count(a)==1,P;m=types.ModuleType('br184q');m.__file__=P;sys.modules['br184q']=m;exec(compile(s.replace(a,a.replace('b == 2','b in (2, 3)')),P,'exec'),m.__dict__)
d210.torch3();print('[law210] 3-bit dither on: kernels, prefill, stored state',flush=True);f=X+'E-0191/code/brn12_191.py';__file__=f;exec(compile(open(f).read(),f,'exec'),globals())
