"""read318n.py (host; owed 17), written 12-31 01:0x before any output of fN: rule in mk318n.py's docstring. Q comes from q179c50V_fQ1..8 (step 317 e), N, G, R from q179c50V_fN1..8, same texts and engine. GATE: G's KL in both runs must agree within 1 % in total and every text within 5 %, else the two runs are not compared"""
import numpy as np,pairsx as P
e='.jsonl.sxe.npz';A,ra=P.load('q179c50V_fQ','../info317e.json','_300g',ext=e);B,rb=P.load('q179c50V_fN','../info318n.json','_300g',ext=e);assert ra==rb and len(ra)==40,(len(ra),len(rb))
for c in('N4_50','N8_50'):
    g='G'+c;s=np.array([[M[g][q][0][M[g][q][1]:M[g][q][2]].sum() for M in(A,B)] for q in sorted(A[g])]);d=abs(s[:,1]/s[:,0]-1);t=s[:,1].sum()/s[:,0].sum();print(c,'G again / G %.4f, largest text %.3f'%(t,d.max()));assert abs(t-1)<=.01 and d.max()<=.05,'GATE: runs do not repeat'
    B['Q'+c]=A['Q'+c]
r=[P.ratio(B,rb,'N'+c,'Q'+c,0.,True,'G'+c) for c in('N4_50','N8_50')];g=[P.ratio(B,rb,'N'+c,'G'+c,0.,True,'G'+c) for c in('N4_50','N8_50')]
for n,x in(('N / Q',r),('N / G',g)): print(n,*('%.3f [%.3f, %.3f] texts %d'%y[:4] for y in x))
print('TAKE THE LAW' if all(x[0]<=1.02 and x[2]<=1.05 for x in r) else 'HEAD PRICES STAY' if any(x[1]>1.02 for x in r) else 'OPEN')
