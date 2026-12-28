"""mk239.py (host): step 239, DO TWO LAYER-0 HEADS CARRY THE 4-BIT DAMAGE? The 40 texts of step 236b, cut at the same token, 19 rows a text, specs q179c50V_o1 .. o8 (k235.sh). D = heads 16 and 17 of layer 0; Z = the other 30 of layer 0; N = all other 766 heads
R | D6 D4 D3 D2 | a4 = 17 alone at 4, b4 = 16 alone at 4 | Z4 Z3 Z2 | N4 N3 (D stays 8) | A6 = all at 6 | A4 = all at 4 | B4 = N at 4, D at 6 | P4, P3 = layers 1-23 at 4 / 3, layer 0 at 6 | C4 = layer 15 heads 20, 21 at 4 | H4 = layer 0 heads 8, 9 at 4
FROZEN 12-29 03:0x, before any output (KL uncut || cut, summed, mean over texts, bootstrap): (i) D4 > D3 and D4 > D2 with the interval of the ratio above 1 = the non-monotone width is real; (ii) N4 at most half of A4 = two heads carry most of the 4-bit damage; if (i) and (ii) fail, step 236a's reading is an artefact of its mixes. Forecast (lead): D4 / D3 = 2, N4 / A4 = .4, A6 below 5 % of A4"""
import json,numpy as np
SP='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/q179c50V_';D=[16,17];Z=[h for h in range(32) if h not in D];L1=list(range(32,768));N=sorted(Z+L1)
A=dict(R=[],D6=[(6,D)],D4=[(4,D)],D3=[(3,D)],D2=[(2,D)],a4=[(4,[17])],b4=[(4,[16])],Z4=[(4,Z)],Z3=[(3,Z)],Z2=[(2,Z)],N4=[(4,N)],N3=[(3,N)],A6=[(6,sorted(D+N))],A4=[(4,sorted(D+N))],B4=[(6,D),(4,N)],P4=[(6,D+Z),(4,L1)],P3=[(6,D+Z),(3,L1)],C4=[(4,[500,501])],H4=[(4,[8,9])]);assert len(A)==19
for b in range(1,9):
    d=json.load(open(SP+f'n{b}.json'));T={};R=[]
    for r in d['rows']: T.setdefault(r['group'],{})['R' if r['meta']['ref'] else 'c' if r['rid'].endswith('_236X2#1') else 'o']=r
    for q,v in T.items():
        t0=v['c']['meta']['tab'][0][0];last=v['R']['meta']['tab'][-1][0]
        for a,w in A.items():
            E={t0:dict(v=[[b_,8,sorted(h)] for b_,h in w])} if w else {};E[last]=dict(l=[['K',0,0,3]]);R.append(dict(v['R'],rid=f'{q}_239{a}#1',meta=dict(v['R']['meta'],tab=[[t,E[t]] for t in sorted(E)],arm='s239'+a,by='step 239',ref=int(a=='R'))))
    json.dump({**{k:v for k,v in d.items() if k!='rows'},'rows':R},open(SP+f'o{b}.json','w'));print(b,len(R),len(T))
