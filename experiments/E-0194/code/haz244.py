"""haz244.py (host, no GPU, POST HOC): does the SUM of p(</think>) on given text (steps 227, 227b; 4,096 tokens after the cut) tell which cut makes free texts close (forks of steps 219 to 225, same items, cut at 2,048, up to 8,192 new tokens)? H is an expected count of closes, not a mean of logs (what close230 was read by)"""
import json,glob,numpy as np
B='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/';A='RAWGQPVDFC';S={};T={};D={}
for a in A:
    for l in open(B+f'q179c50V_g{a}1.jsonl'):
        x=json.loads(l);i=x['rid'].split('_')[0];S[a,i]=np.exp(np.array(x['st'],float)[2048:6143,1]);T[i]=x['meta']['task']
for f in glob.glob(B+'results/side_cal_*.json')+[B+'results/side_219.json']:
    for k,v in json.load(open(f)).items():
        if k[0]=='h' and 'closed' in v: D[k]=v
rg=np.random.default_rng(244)
from scipy.stats import spearmanr
for t in('math','zebra'):
    ids=sorted(i for i in T if T[i]==t);al=sorted({k.split('|')[1] for k,v in D.items() if v['task']==t});print('##',t,len(ids),'replayed;',len(al),'forked')
    HR=np.array([S['R',i].sum() for i in ids]);X=[];Y=[];Z=[]
    for a in A:
        H=np.array([S[a,i].sum() for i in ids]);c=[D[f'h{a}{s}|{i}'] for i in al for s in '12' if f'h{a}{s}|{i}' in D];cs=[D[f'h{a}{s}|{i}'] for i in ids for s in '12' if f'h{a}{s}|{i}' in D]
        if not c: print(a,'no fork');continue
        ix=rg.integers(0,len(ids),(4000,len(ids)));lo,hi=np.quantile(H[ix].mean(1),[.025,.975]);top=np.sort(H)[::-1];pc=1-np.exp(-H)
        f=lambda k,c:100*np.mean([v[k] for v in c]);early=100*np.mean([v['closed'] and v['n']<=4096+600 for v in cs])
        print(a,'H %.3f [%.3f, %.3f]'%(H.mean(),lo,hi),'trim top 3: %.3f'%top[3:].mean(),'P(close) 1-e^-H %.1f %%'%(100*pc.mean()),'| forks: closed all %.1f'%f('closed',c),'replayed items %.1f'%f('closed',cs),'ended by ~4,700 new %.1f'%early,'right %.1f'%f('right',c),'(n',len(c),')')
        X.append(pc.mean());Y.append(f('closed',cs));Z.append(top[3:].mean())
    print('Spearman P(close) against closed: %.3f; trimmed H %.3f'%(spearmanr(X,Y)[0],spearmanr(Z,Y)[0]))
    for a in 'RWDC':
        H=np.array([S[a,i].sum() for i in ids]);y=np.array([np.mean([D[f'h{a}{s}|{i}']['closed'] for s in '12']) for i in ids]);print('  within arm',a,'text by text Spearman %.2f'%spearmanr(H,y)[0])
