"""part322b.py = part322.py with the own-text forecast grouped by text (p164). part322.py KEY PLAN (host): p163 point 1: single 2-bit cuts split by the last width our queue J gives the unit; measured (set A) against forecast from the SAME text's prices; and GGA's cost for the same units. puzzles / others apart"""
import json,sys,numpy as np,sol322b as S,sol322c as C
from scipy.stats import spearmanr as sp
def own(pr,texts):
    """own-text state prices at 2 bit, one row a TEXT (mean of its draws): S.rates gives a row a text AND draw, in file order (p164)"""
    return np.array([S.rates(pr,[t])[0].mean(0)[:,:,-1] for t in texts])
D=S.D;key,plan=sys.argv[1:3];I=json.load(open(f'../info322_{key}.json'));pr=[f'pr322b_{key}_{i}' for i in range(4)]
sB,kB,_=S.rates(pr,I['B']);sA=own(pr,I['A'])[...,None];cg=C.rates(pr)[2];cg=np.asarray(cg).mean(0)[:,:,-1]
A=json.load(open(D+f'E-0191/specs/{plan}.json'))['arms'];J=[a for a in A if a['name']=='J'][0];w={tuple(x[:2]):x[2] for x in J['state']};[w.__setitem__(tuple(e[2:4]),e[4]) for e in J['ev'] if e[1]=='s'];kw={}
[kw.__setitem__(tuple(e[2:5]),e[5]) for e in J['ev'] if e[1]=='k']
M={}
for i,t in enumerate(I['A']):
    for p in(['ap','aq','bp','bq'] if key=='nemo4b' and i in(0,4,6) else 'ab'):
        z=np.load(D+f'E-0194/b/rs322_{key}_{i}{p}.jsonl.kl.npz')
        for n,y in zip(json.loads(str(z['names'][0]))[1:],z['kl'][0][1:]): M.setdefault(n,{})[i]=float(np.nanmean(y))
U=[tuple(map(int,n.split('|')[1:])) for n in M if n[0]=='s'];Y=np.array([[M[f's|{l}|{h}'][i] for i in range(len(I['A']))] for l,h in U]);fa=np.array([[sA[i][l,h,-1] for i in range(len(I['A']))] for l,h in U]);fb=np.array([sB.mean(0)[l,h,-1] for l,h in U]);g=np.array([cg[l,h] for l,h in U]);W=np.array([w.get(u,8) for u in U])
print('order of I[A] in rates assumed as listed:',I['A'])
for b in(8,6,4,3,2):
    m=W==b
    if m.any(): print(f'J ends at {b} bit: {m.sum()} heads, measured sum {Y[m].sum(0).mean():.4f} own-text forecast {fa[m].sum(0).mean():.4f} set B forecast {fb[m].sum():.4f}; ratio measured / own {Y[m].sum()/fa[m].sum():.2f}; rank ours {sp(fb[m],Y[m].mean(1))[0]:.2f} GGA {sp(g[m],Y[m].mean(1))[0]:.2f}')
print('rank, all heads: ours',round(sp(fb,Y.mean(1))[0],3),'GGA',round(sp(g,Y.mean(1))[0],3),'between halves of the texts (ceiling)',round(sp(Y[:,::2].mean(1),Y[:,1::2].mean(1))[0],3))
o=np.argsort(-Y.mean(1))
for j in o[:16]: print(U[j],'J last',W[j],'measured %.5f'%Y[j].mean(),'own forecast %.5f'%fa[j].mean(),'set B %.5f'%fb[j],'by text / own',np.round(Y[j]/fa[j],2).tolist())
m=W==2;print('2-bit heads: measured sorted',np.sort(Y[m].mean(1)).round(5).tolist(),'halves rank',round(sp(Y[m][:,::2].mean(1),Y[m][:,1::2].mean(1))[0],2));print('smallest single cut of each text',Y.min(0).round(5).tolist(),'median',np.median(Y,0).round(5).tolist())
f=Y.min(0);print('after taking the text\'s smallest cut off: 2-bit heads measured sum',round(float((Y[m]-f).sum(0).mean()),5),'own forecast',round(float(fa[m].sum(0).mean()),5),'set B',round(float(fb[m].sum()),5))
