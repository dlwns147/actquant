"""nod209.py --spec S --out O (step 209): brn12_191.py (law of one write in the engine; what made slide 'share of the change lost') with the 2-bit dither OFF: E170_DM=0. br184q.py and br190.py refuse 0 by an assert only; their sources run with that one assert relaxed (as ref166.py does), nothing else changes. With E170_DM=1 it is brn12_191.py itself"""
import os,sys,types
X='/SSD/actquant_rloop/work/rloop/experiments/'
def load(n,a,b):
    P=next(os.path.join(p,n+'.py') for p in sys.path if os.path.exists(os.path.join(p,n+'.py')));s=open(P).read();assert s.count(a)==1,(P,s.count(a));m=types.ModuleType(n);m.__file__=P;sys.modules[n]=m;exec(compile(s.replace(a,b),P,'exec'),m.__dict__);print('[nod209]',P,'assert relaxed',flush=True)
sys.path[:0]=[X+'E-0191/code',X+'E-0190/code',X+'E-0190/codeq']
if os.environ['E170_DM']=='0':
    load('br184q',"assert int(os.environ.get('E170_DM', '0')) == 1","assert int(os.environ.get('E170_DM', '0')) in (0, 1)");load('br190',"assert d170.DM == 1","assert d170.DM in (0, 1)")
    import torch,d170,packed98 as PK;d170.TT=torch.zeros(24,PK.MF,dtype=torch.int32,device='cuda');d170.SB=torch.zeros(PK.MF,dtype=torch.int32,device='cuda');print('[nod209] dither off; the encode count is a buffer of zeros the kernels take as an argument and do not use',d170.DM,PK.MF,flush=True)
f=X+'E-0191/code/brn12_191.py';__file__=f;exec(compile(open(f).read(),f,'exec'),globals())
