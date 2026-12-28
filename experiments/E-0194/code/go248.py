"""go248.py SCRIPT ARGS (step 248) = go245.py + the end check of state159b.py (run inside state207.py) counts right for a head that enters one store twice (r3462: its first arrival was overwritten): expected writes read from the head's path, each store its LAST stay (the engine's counter starts again at each entry), 8 bit = prompt to first leave. Heads with no second entry keep the old check. From go245.py: (step 245) = go207.py (read, not edited) with ONE change: a state head may also go UP in width (its matrix is decoded and encoded once at the new width, as at every step of X; queue copied). joint207.py and state207.py are changed when they are imported; files stay. verify245.py is the outside check"""
import os,sys,importlib.util
from importlib.machinery import SourceFileLoader
_h=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,_h)
CH={'joint207':(("assert d<0 and (w<h or w==h and K<s.hk[x]) and (to==0 or use[to-2][x])","assert d!=0 and K==s.hk[x]==8 and w!=h and to>0 and use[to-2][x]"),),
    'state207':(("assert all(k!=1 and (W8(to,j,h)<W8(k,j,h) or k==to and u<q) for k,h,q,u in zip(fr,hs,K0,K1))","assert all(k!=1 and k!=to and u==q==8 for k,h,q,u in zip(fr,hs,K0,K1))"),
        ('_alloc,_ok,_finish=alloc,ok,finish;','''def _twice(N,p,la,path):
    c=0
    for r,q in path.items():
        by={}
        for n,x,b in q: by.setdefault(x,[]).append((n,1 if b is None else 2+X.wid.index(b)))
        for x,e in by.items():
            if len({k for _,k in e})==len(e): continue
            c+=1;j,h=x//32,x%32;assert all(a[0]<b[0] for a,b in zip(e,e[1:]));N[:,r,j,h]=0;N[0,r,j,h]=e[0][0]-p[r]
            for (n,k),m in zip(e,[v[0] for v in e[1:]]+[la[r]]): N[k,r,j,h]=m-n
    print('[go248] heads that entered one store twice, counted from their path:',c,flush=True);return N
_wr0,_fin0=writes,finish
def writes(w,p,la): return _twice(_wr0(w,p,la),p,la,X.pth)
def finish(out,p,la,want,path): X.pth=path;return _fin0(out,p,la,want,path)
_alloc,_ok,_finish=alloc,ok,finish;'''))}
class _L(SourceFileLoader):
    def get_code(self,name):
        s=open(self.path).read()
        for a,b in CH[name]: assert s.count(a)==1,('go248: the text has changed',name,s.count(a));s=s.replace(a,b)
        print('[go248]',name,'changed: heads may go up',flush=True);return compile(s,self.path,'exec')
class _F:
    @staticmethod
    def find_spec(name,path=None,target=None):
        if name in CH: p=os.path.join(_h,name+'.py');return importlib.util.spec_from_file_location(name,p,loader=_L(name,p))
sys.meta_path.insert(0,_F);_p=os.path.join(_h,'go207.py');exec(compile(open(_p).read(),_p,'exec'),globals())
