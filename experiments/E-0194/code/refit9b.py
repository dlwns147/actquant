"""refit9b.py make W (container or host) : one more secant step for U{W} from (nothing, ZERO) and (U{W}u, its law), heads outside the fit's range keep no correction -> coef/U{W}r.none_cmp.npz
   refit9b.py judge W [CONST=r]: the bound frozen 12-30 11:1x on the law texts: mean absolute rest of b, c over all heads <= .03 and heads off by > .1 hold <= 5 % of the write energy
   refit9b.py take W: U{W}u.none files kept as *.first, the refit's put in their place (host)"""
import sys,os,shutil;A_=sys.argv[1:];import numpy as np
HERE=os.path.dirname(os.path.abspath(__file__));s=open(HERE+'/q9_fit.py').read();s=s[:s.index('\ndef show')];exec(compile(s,HERE+'/q9_fit.py','exec'));w=int(A_[1]);P=f'U{w}'
if A_[0]=='make':
    l0,a=law(P,'ZERO','law');l1,b=law(P,'u','law');h0=coef(P+'u');h=np.stack(K.second([(np.zeros_like(h0),np.clip(l0,LO,HI)),(h0,l1)]),-1);h[...,0]=0;h[~(a&b)]=0;save(P+'r',h,P)
elif A_[0]=='judge':
    c=A_[2] if len(A_)>2 else 'r';r,ok=law(P,c,'law');g=np.load(path(P,c,'law'))['gram'].astype(float).sum(0);en=g[...,1,1]+g[...,2,2];off=(np.abs(r[...,1:])>.1).any(-1);m=np.abs(r).mean((0,1));sh=en[off].sum()/en.sum();print(P,c,'mean abs a b c',m.round(4),'fit range',ok.sum(),'heads off > .1',off.sum(),'share of write energy',sh.round(4),'PASS' if m[1:].max()<=.03 and sh<=.05 else 'FAIL')
else:
    L=[(f'{Q}/coef/{P}u.none_cmp.npz',f'{Q}/coef/{P}r.none_cmp.npz')]+[(f'{Q}/law/{P}.u.law.none.jsonl{x}',f'{Q}/law/{P}.r.law.none.jsonl{x}') for x in('','.cmp.npz','.gain.npz','.info.json','.loss.npy','.rsr.npz')]
    assert all(os.path.exists(a) and os.path.exists(b) and not os.path.exists(a+'.first') for a,b in L)
    for a,b in L: os.rename(a,a+'.first');shutil.copy2(b,a)
    print('taken',P)
