"""refill285p.py (step 285): refill235.py's paired replay (text read at run time, not edited; OUT.sx.npz = law of every row against its group's reference row) on refill285.py. With --driver joint207 it stays on refill207.py: the present path, for the smoke's comparison
E285_CRC=1 (smoke): after every step crc32 of codes, scales and queue of every head at each block end -> hcrc of OUT.s159.npz, as gpu tests of steps 159 to 207 read it; state285.probe looks at the dropped rows"""
import os,sys
_h5=os.path.dirname(os.path.abspath(__file__));_f5=os.path.join(_h5,'refill235.py');_t5=open(_f5).read();_d5=sys.argv[sys.argv.index('--driver')+1];assert _d5 in('joint207','joint285'),_d5
def after285(sl,live):
    if os.environ.get('E285_CRC')!='1': return
    import numpy as np;S=RF.g['S158']
    if S.X.crc is None: S.X.crc=np.zeros((RF.MF,RF.end()//128+2,24,32),np.int64)
    S.stored(sl,live)
    if hasattr(S,'probe'): S.probe(sl,live)
for _x,_y in(("\"        P2=pair234(sl,lsm,lg,ch,smp,live)\\n","\"        after285(sl,live);P2=pair234(sl,lsm,lg,ch,smp,live)\\n"),*((("'refill207.py')","'refill285.py')"),) if _d5=='joint285' else ())): assert _t5.count(_x)==1,('refill235.py has changed',_t5.count(_x),_x);_t5=_t5.replace(_x,_y)
exec(compile(_t5,_f5,'exec'),globals())
