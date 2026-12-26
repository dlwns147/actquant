"""why116.py (host), post hoc after step 116: heads where I7 and G7 hold fewer bits than every plan that keeps field names (HX1017, A2, DB7, U4S, G8), their share of the log-odds prices, and whether single texts with slips stand out in the predicted shift"""
import io,contextlib,numpy as np
with contextlib.redirect_stdout(io.StringIO()): exec(open(__file__.replace('why116','read116')).read())
b={p:W[IX[p]] for p in PL};lo2=np.maximum(b['I7'],b['G7']);hi=np.min([b[p] for p in('HX1017','A2','DB7','U4S','G8')],0);h7=np.min([b[p] for p in('HX1017','A2','DB7')],0)
print('width counts',{p:np.bincount(IX[p],minlength=5).tolist() for p in PL});c=np.flatnonzero(lo2<hi);print('starved in I7 and G7 against all five:',len(c));
L=np.mean([(pick(S[w],'I7')[...,0]**2).sum(0) for w in('r1','r2')],0);LH=np.mean([(pick(S[w],'HX1017')[...,0]**2).sum(0) for w in('r1','r2')],0)
print('ADD price of I7',L.sum().round(),'in them',L[c].sum().round(),'| HX1017',LH.sum().round(),'in them',LH[c].sum().round())
for h in c[np.argsort(-L[c])][:40]: print((h//32,h%32),{p:int(b[p][h]) for p in PL},f'ADD I7 {L[h]:.0f} HX {LH[h]:.0f}')
for n,q in(('I7 < HX1017',b['I7']<b['HX1017']),('I7 = 2, HX1017 > 2',(b['I7']==2)&(b['HX1017']>2)),('I7 > HX1017',b['I7']>b['HX1017'])): print(n,q.sum(),'by layer',np.bincount(np.flatnonzero(q)//32,minlength=24).tolist(),f'ADD I7 {L[q].sum():.0f} HX {LH[q].sum():.0f}')
