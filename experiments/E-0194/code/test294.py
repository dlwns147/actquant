"""test294.py: TEST 0 of step 294. Static KL a token of X's plans (m294_x294a_*, window 2,560 to 4,608 of the text) against X's real gradual KL of the same texts (step 285 replays, true X), each text's own cut times; J from .3 to .9 of the freed bytes"""
import sys,glob,json,numpy as np;sys.argv=[sys.argv[0],'d'];import plan293 as Z
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';st={}
for f in sorted(glob.glob(D+'E-0191/out/f/m294_x294a_*.npz')):
    z=np.load(f);names=[str(x) for x in z['names']]
    for g,k in zip(z['groups'],z['kl']): st[str(g)]=k[0]/2048
G={};keys=set();TX={}
for b in range(1,9):
    for y in json.load(open(D+f'E-0191/specs/q179c50V_h285_p{b}.json'))['rows']: TX[y['group']]=y
for f in sorted(glob.glob(D+'E-0194/b/q179c50V_h285_*.sx.npz')):
    z=np.load(f)
    for n in z.files:
        if '_' in n: g,a=n[:-2].split('_',1);keys.add((a,f.split('h285_')[1][0]));G.setdefault(a,{})[g]=(z,n)
print(sorted(keys));cols=None;arm=next(a for a in('285XN4_50','288XN4_50','285X','285XN450') if a in G) if any(a in G for a in('285XN4_50','288XN4_50','285X','285XN450')) else None;print('arm',arm,len(st))
if arm:
    F=[.3,.4,.5,.55,.6,.65,.7,.75,.8,.85,.9];R=[];C=[]
    for g,s in st.items():
        if g not in G[arm]: continue
        z,n=G[arm][g];v=z[n][:,2].astype(float);p=len(TX[g]['prompt_ids']);t=[Z.at('N4',.5,p,f)[0] for f in F];l=np.log(s[:len(F)]);hi=min(t[-1]+128,len(v));x=np.arange(t[0],hi);pr=np.exp(np.interp(x,t,l));R.append((pr.sum(),v[t[0]:hi].sum()));C.append([(s[i],v[t[i]:t[i]+128].mean()) for i in range(len(F))])
    R=np.array(R);C=np.array(C);b=np.random.default_rng(0).integers(0,len(R),(20000,len(R)));q=np.quantile(R[b,0].sum(1)/R[b,1].sum(1),(.025,.975));print('texts',len(R),'static path sum / gradual',(R[:,0].sum()/R[:,1].sum()).round(3),q.round(3),'per text corr',np.corrcoef(*R.T)[0,1].round(3))
    for i,f in enumerate(F): print(f,'static %.2f gradual %.2f m nats a token, difference %.2f'%(*(1e3*C[:,i].mean(0)),1e3*(C[:,i,1]-C[:,i,0]).mean()))
