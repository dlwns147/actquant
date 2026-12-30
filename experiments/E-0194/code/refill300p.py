"""refill300p.py (step 300): refill235.py's paired replay (text read at run time, not edited; OUT.sx.npz = law of every row against its group's reference row) on refill300.py
E300_CRC=1 (smoke): crc32 of codes, scales and queue of every head at block ends -> hcrc of OUT.s159.npz, as E285_CRC in refill285p.py; E300_CHK=1: fill300.probe looks at the codes of fill rows after every step"""
import os,sys
_h3p=os.path.dirname(os.path.abspath(__file__));_f3=os.path.join(_h3p,'refill235.py');_t3=open(_f3).read();assert sys.argv[sys.argv.index('--driver')+1]=='joint300'
def after300(sl,live):
    S=RF.g['S158']
    if os.environ.get('E300_CRC')=='1':
        import numpy as np
        if S.X.crc is None: S.X.crc=np.zeros((RF.MF,RF.end()//128+2,24,32),np.int64)
        S.stored(sl,live)
    if hasattr(S,'probe'): S.probe(sl,live)
for _x,_y in(("\"        P2=pair234(sl,lsm,lg,ch,smp,live)\\n","\"        after300(sl,live);P2=pair234(sl,lsm,lg,ch,smp,live)\\n"),("'refill207.py')","'refill300.py')")):
    assert _t3.count(_x)==1,('refill235.py has changed',_t3.count(_x),_x);_t3=_t3.replace(_x,_y)
exec(compile(_t3,_f3,'exec'),globals())
