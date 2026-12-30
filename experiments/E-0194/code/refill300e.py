"""refill300e.py (step 300 b) = refill300p.py (paired replay on refill235.py's text, read at run time) + an EXACT-STATE reference. Rows with meta.exact = 1 (and meta.x, see exact300.py) are a second reference of their
group: besides OUT.sx.npz (every row against the row meta.ref = 1, unchanged) every token of every row is held against the exact row too -> OUT.sxe.npz (same COL, one array a rid; q = the row, p = the exact row,
so kl_pq = KL(exact || row); R against exact is the R row's array, exact against itself is 0). A batch without exact rows writes no .sxe.npz and is refill300p.py's run.
joint300.text() is changed in memory, not on disk (the chain refill207 > 179w knows the driver by the name joint300): exact300.on in the place of fill300.on; the extra-loss ledger (XL) counts no write of an exact row
and takes no sample of it (nothing is coded)"""
import os,sys
_h3e=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,_h3e);_f3=os.path.join(_h3e,'refill235.py');_t3=open(_f3).read();assert sys.argv[sys.argv.index('--driver')+1]=='joint300'
import joint300
_text0=joint300.text
def _text_e():
    s,F=_text0()
    for a,b in(("import fill300;fill300.on(S158,SPEC['rows']);","import exact300;exact300.on(S158,SPEC['rows']);"),
        ("        if XL.on[r] and g and g[-1]==XL.TE: ","        if J.ex[r]: XL.on[r]=False;XL.m[r]=0.\n        if XL.on[r] and g and g[-1]==XL.TE: "),
        ("if XL.chk and (","if XL.chk and not J.ex[r] and (")): assert s.count(a)==1,('refill300e: the text has changed',s.count(a),a);s=s.replace(a,b)
    return s,F
joint300.text=_text_e
def after300(sl,live):
    S=RF.g['S158']
    if os.environ.get('E300_CRC')=='1':
        import numpy as np
        if S.X.crc is None: S.X.crc=np.zeros((RF.MF,RF.end()//128+2,24,32),np.int64)
        S.stored(sl,live)
    if hasattr(S,'probe'): S.probe(sl,live)
    if os.environ.get('E300_CHK')=='1' and hasattr(S.X,'eprobe'): S.X.eprobe(sl,live)
def pair300e(sl,lsm,lg,ch,smp,live):
    if not any(sl.items[r]['x']['meta'].get('exact')==1 for r in live): return None
    return pair234(sl,lsm,lg,ch,smp,live,'exact')
for _x,_y in(("def pair234(sl,lsm,lg,ch,smp,live):","def pair234(sl,lsm,lg,ch,smp,live,key='ref'):"),
    ("if S[r]['x']['meta'].get('ref')==1:","if S[r]['x']['meta'].get(key)==1:"),
    ("\"        P2=pair234(sl,lsm,lg,ch,smp,live)\\n","\"        after300(sl,live);P2=pair234(sl,lsm,lg,ch,smp,live);P3=pair300e(sl,lsm,lg,ch,smp,live)\\n"),
    ("it.setdefault('sx',[]).append(P2[r].copy())\\n","it.setdefault('sx',[]).append(P2[r].copy());P3 is None or it.setdefault('sxe',[]).append(P3[r].copy())\\n"),
    ("for x,it in zip(rows,its)})\\n","for x,it in zip(rows,its)});any('sxe' in it for it in its) and np.savez_compressed(a.out+'.sxe.npz',COL=np.array(COL),**{x['rid']:np.stack(it['sxe']) for x,it in zip(rows,its)})\\n"),
    ("'refill207.py')","'refill300.py')")):
    assert _t3.count(_x)==1,('refill235.py has changed',_t3.count(_x),_x);_t3=_t3.replace(_x,_y)
exec(compile(_t3,_f3,'exec'),globals())
