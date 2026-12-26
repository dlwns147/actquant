"""read119.py (host): step 119, written before output: slip per text of I7 on the second half of step 114's texts: again (s), rows reversed (r), dyn106 same order (o); HXp reversed"""
import json,os,numpy as np
A='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';lp=lambda f:{r['rid']:np.array(r['st'],float)[:,0] for r in map(json.loads,open(A+f))};Z=lp('E-0191/out/f/t96_1_ZERO.jsonl')
F=dict(I7='t114_I7_1',s='t119s_I7',r='t119r_I7',o='t118_I7o',HXp='t114_HXp_1',HXr='t119r_HXp');V={k:lp(f'E-0194/b/{f}.jsonl') for k,f in F.items() if os.path.exists(A+f'E-0194/b/{f}.jsonl')};SP={x['rid']:x for x in json.load(open(A+'E-0191/specs/t96_1.json'))['rows']};R=[r for r in sorted(SP) if SP[r]['meta']['task']=='zebra'];TE=248069
def sl(d):
    o=[]
    for r in R: g=SP[r]['hist'];n=len(g)-1;e=Z[r][:n];i=np.arange(n);u=(i>=g.index(TE))&(e>=np.log(.99));o.append(100*(np.exp(e[u])-np.exp(d[r][:n][u])).sum())
    return np.array(o)
S={k:sl(v) for k,v in V.items()};print('texts',len(R));[print(k,'mean %.1f'%v.mean(),'texts > 50:',[(R[i][5:10],round(v[i])) for i in np.argsort(-v) if v[i]>50]) for k,v in S.items()]
for k in('s','r','o'):
    if k in V: d=np.array([np.abs(V[k][r][:len(SP[r]['hist'])-1]-V['I7'][r][:len(SP[r]['hist'])-1]).mean() for r in R]);print(k,'against step 114: identical texts',int((d==0).sum()),'mean |difference| of log p %.4f'%d.mean(),'Pearson of slip %.2f'%np.corrcoef(S[k],S['I7'])[0,1])
