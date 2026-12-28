"""close230.py (host, p112): the replays of step 227 again: change of the closing probability (sum over the 4,096 given tokens of p(</think>), nothing lowered minus arm; and at line starts) beside the entropy change, puzzles"""
import json,numpy as np
B='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/';A='RAWGQPVDFC';S={};T={}
for a in A:
    for l in open(B+f'q179c50V_g{a}1.jsonl'):
        x=json.loads(l);i=x['rid'].split('_')[0];S[a,i]=np.array(x['st'],float)[2048:6143];T[i]=x['meta']['task'] if 'meta' in x else None
rg=np.random.default_rng(230)
for t in('zebra','math'):
    I=sorted(i for i in T if T[i]==t);bt=rg.integers(0,len(I),(4000,len(I)));print('##',t,len(I),'sum p(</think>) a text, nothing lowered %.3f'%np.mean([np.exp(S['R',i][:,1]).sum() for i in I]))
    for a in A[1:]:
        d=np.array([np.exp(S[a,i][:,1]).sum()-np.exp(S['R',i][:,1]).sum() for i in I]);r=d;q=np.array([(S[a,i][:,1]-S['R',i][:,1]).mean() for i in I]);e=np.array([(S[a,i][:,3]-S['R',i][:,3]).mean() for i in I])
        print(a,'sum p(close) %+.4f [%+.4f, %+.4f]'%(d.mean(),*np.percentile(d[bt].mean(1),[2.5,97.5])),'| mean log p(close) %+.3f [%+.3f, %+.3f]'%(q.mean(),*np.percentile(q[bt].mean(1),[2.5,97.5])),'| entropy %+.4f'%e.mean())
