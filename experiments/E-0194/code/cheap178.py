"""cheap178.py (host): partner p91: cheapest state heads cost 2.90 [1.19, 4.93] times the score. Replay today's method (A2 widths, greedy, price R) with the cheap heads' price times x: how much worse is R's own order than the order that knew x, both priced with x? Cheap = the least-priced heads a byte that hold q of the state's bytes (C1's share of C is half; C is 450 heads): q = .25, .35, .5 cover it"""
import os,sys
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE)
import numpy as np,statistics,main164 as M,solve164r as S,solve164 as S4
for c in 'abc':
    G=M.groups(c);k,v=max(G.items(),key=lambda x:len(x[1]));p=statistics.median_low(sorted(v))
    for q in(.25,.35,.5):
        P=S.RF.load(os.path.join(HERE,'priceR164.npz'));C,*_=S.case(P,M.CL[c][0],p,'one');t=S4.greedy(C);r=C.C[:C.S,0]/C.B;o=np.argsort(r);ch=C.x[o[np.cumsum(C.B[o])<=q*C.B.sum()]]
        for x in(1.19,2.9,4.93):
            P2=dict(P);a=P['a_st'].copy();a[ch]*=x;P2['a_st']=a;D,*_=S.case(P2,M.CL[c][0],p,'one');u=S4.greedy(D);print(M.CL[c][0],f'cheap {len(ch)} heads x{x}: R order {D.cost(t):.3f}, corrected order {D.cost(u):.3f} nats ({100*(D.cost(t)/D.cost(u)-1):+.1f} %); cheap heads hold {P["a_st"][ch].sum()/P["a_st"].sum()*100:.2f} % of the state price',flush=True)
