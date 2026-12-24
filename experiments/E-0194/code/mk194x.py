"""mk194x.py: step 22. LHa and LC9a (forgetting only) forget in the same 403 heads and differ in P (only HX1017 forgets) and N (only C9 forgets). LPN = LC9a + P (both forget), L00 = LC9a - N (neither), LP4 = LC9a + the 4 heads of P that are in the 22. Values of the other plan as measured. Specs = halves of the L22 runs"""
import numpy as np
R='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';C=R+'E-0191/out/coef/';z=dict(np.load(C+'LC9a_lin.npz'));h=np.load(C+'LHa_lin.npz')['a'];c=z['a'];own=np.load(C+'L22_lin.npz')['a']!=0
G=np.load(R+'E-0194/grp194.npz');P,N=G['P'],G['N'];assert P.sum()==16 and N.sum()==16 and not (P&N).any()
for n,a in(('LPN',np.where(P,h,c)),('L00',np.where(N,h,c)),('LP4',np.where(P&own,h,c))):
    y=dict(z,a=a.astype(c.dtype));np.savez(C+n+'_lin.npz',**y);print(n,'heads < -.01',int((a<-.01).sum()),'sum',round(float(a.sum()),2),'changed against LC9a',int((a!=c).sum()),'b, c zero',not y['b'].any() and not y['c'].any())
    for k in('0a','0b','1a','1b'): open(R+f'E-0191/specs/f{n}_{k}.json','w').write(open(R+f'E-0191/specs/fL22_{k}.json').read())
