"""go245.py SCRIPT ARGS (step 245) = go207.py (read, not edited) with ONE change: a state head may also go UP in width (its matrix is decoded and encoded once at the new width, as at every step of X; queue copied). joint207.py and state207.py are changed when they are imported; files stay. verify245.py is the outside check"""
import os,sys,importlib.util
from importlib.machinery import SourceFileLoader
_h=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,_h)
CH={'joint207':(("assert d<0 and (w<h or w==h and K<s.hk[x]) and (to==0 or use[to-2][x])","assert d!=0 and K==s.hk[x]==8 and w!=h and to>0 and use[to-2][x]"),),
    'state207':(("assert all(k!=1 and (W8(to,j,h)<W8(k,j,h) or k==to and u<q) for k,h,q,u in zip(fr,hs,K0,K1))","assert all(k!=1 and k!=to and u==q==8 for k,h,q,u in zip(fr,hs,K0,K1))"),)}
class _L(SourceFileLoader):
    def get_code(self,name):
        s=open(self.path).read()
        for a,b in CH[name]: assert s.count(a)==1,('go245: the text has changed',name,s.count(a));s=s.replace(a,b)
        print('[go245]',name,'lets a head go up',flush=True);return compile(s,self.path,'exec')
class _F:
    @staticmethod
    def find_spec(name,path=None,target=None):
        if name in CH: p=os.path.join(_h,name+'.py');return importlib.util.spec_from_file_location(name,p,loader=_L(name,p))
sys.meta_path.insert(0,_F);_p=os.path.join(_h,'go207.py');exec(compile(open(_p).read(),_p,'exec'),globals())
