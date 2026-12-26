import zipfile,pickle,io,numpy as np
from collections import Counter
from grp141 import keep,groups
class U(pickle.Unpickler):
    def find_class(s,m,n):
        if m.startswith('numpy') or m in('collections','_codecs','builtins'): return super().find_class(m,n)
        if m=='torch._utils' and n.startswith('_rebuild_tensor'): return lambda st,off,size,stride,*a: np.lib.stride_tricks.as_strided(st[off:],size,[x*st.itemsize for x in stride]).copy()
        return n if n.endswith('Storage') else type(n,(),{})
def load(p):
    z=zipfile.ZipFile(p);b=[n for n in z.namelist() if n.endswith('data.pkl')][0];r=b[:-8];u=U(io.BytesIO(z.read(b)))
    D={'LongStorage':'i8','IntStorage':'i4','FloatStorage':'f4','ByteStorage':'u1','BoolStorage':'?','DoubleStorage':'f8','ShortStorage':'i2','CharStorage':'i1'}
    u.persistent_load=lambda x:np.frombuffer(z.read(r+'data/'+x[2]),D[x[1]]);return u.load()
R='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';S,F=groups(keep())
for n,f in dict(HX1017='E-0183/plans/HX1017.pt',E32='E-0194/E32.pt',DB7='E-0189/plans/DB7.pt').items():
    p=load(R+f)['plan'];w=np.stack([np.asarray(p[k][0]) for k in sorted(p)]).astype(int)
    for g,m in dict(all=np.ones_like(S),fast=F,mid=~(S|F),slow=S).items(): print(n,g,int(m.sum()),sorted(Counter(w[m].tolist()).items()),'mean bits',round(w[m].mean(),2))
