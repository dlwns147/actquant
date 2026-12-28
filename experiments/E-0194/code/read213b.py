"""read213b.py: step 213, real schedules. Against R (nothing lowered) on the same 64 given texts: extra loss a token, and CLOSE = sum over the window of p(</think>) (expected closes of a text that in fact goes on), arm / X
FROZEN before any output, window = first cut (5,120) to 11,136 for X, O, T, B and 0 to 11,136 for V, Q0:  the reading PASSES if close is lower than X's for V, T and O alike (measured right answers: V -5.0 at N8, T -7.0 at N4, O -2.0 at N8) with V's and T's intervals below 1; the loss a token is read by the same rule beside it. B is a FORECAST: its sign is written before its answers are opened"""
import json,sys,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/';N=dict(R='q179c50V_R',X='q179b50X_r',O='q179b50O_r',V='q179b50V_r',T='q179a50T_r',B='q179a50B_r',Q0='q179b50V_q');L=11135  # the last given token has no step record of its own: one token off the frozen window
S={a:{x['rid'].split('_')[0]:np.array(x['st'][:L],float) for x in map(json.loads,open(D+n+'.jsonl'))} for a,n in N.items()};K=sorted(S['R']);g=np.random.default_rng(0);I=g.integers(0,len(K),(20000,len(K)))
f=lambda v:f'{v.mean():.4f} [{np.quantile(v[I].mean(1),.025):.4f}, {np.quantile(v[I].mean(1),.975):.4f}]'
lo=lambda a,i,j:np.array([(S['R'][k][i:j,0]-S[a][k][i:j,0]).mean() for k in K]);cl=lambda a,i,j:np.array([np.exp(S[a][k][i:j,1]).sum() for k in K])
def r(u,v): b=u[I].sum(1)/v[I].sum(1);return f'{u.sum()/v.sum():.2f} [{np.quantile(b,.025):.2f}, {np.quantile(b,.975):.2f}]'
def h(a,b,i,j): d=np.array([(S[a][k][i:j,1]-S[b][k][i:j,1]).mean() for k in K]);return f(d)
for i,j in((0,1024),(1024,5120),(5120,8192),(8192,L),(5120,L),(0,L)):
    print(f'--- new tokens {i} to {j}: expected closes a text under R {f(cl("R",i,j))}')
    for a in N:
        if a!='R': print(f'  {a:2s} loss {f(lo(a,i,j))} | minus X {f(lo(a,i,j)-lo("X",i,j))} | closes / R {r(cl(a,i,j),cl("R",i,j))} | closes / X {r(cl(a,i,j),cl("X",i,j))} | mean log p(close) - X {h(a,"X",i,j)}')
