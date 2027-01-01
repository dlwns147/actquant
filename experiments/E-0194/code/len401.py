"""len401.py (host; i36, Claude's H2): does a state FIXED at few bits make texts LONGER? Items both arms of a pair ended, step 401 main cells, tokens fixed / method (ratio of sums of logs, items resampled, 95 %). Kill of H2: 8K fixed 4 bit holds 1.00. Conditioning on both ended favours short texts in the arm with the smaller memory, so it is read beside on items whose text in BOTH arms stays under half the fixed arm's limit, and by the noise floor Ov / Og (same plan, new draws)"""
import json,numpy as np
B='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';R=lambda c,a:json.load(open(B+f'E-0194/b/results/side_q179{c}50{a}.json'))['rows'];g=np.random.default_rng(0)
def ratio(X,P,ok):
    v={}
    for i in P:
        if i in X and X[i]['stopped'] and P[i]['stopped'] and ok(X[i],P[i]): v.setdefault(i[:-2],[]).append(np.log(P[i]['n']/X[i]['n']))
    k=[np.array(x) for x in v.values()]
    if len(k)<10: return 'too few'
    s=np.array([x.sum() for x in k]);n=np.array([len(x) for x in k]);I=g.integers(len(k),size=(10000,len(k)));b=np.exp(s[I].sum(1)/n[I].sum(1));return '%.3f [%.3f, %.3f] n %d'%(np.exp(s.sum()/n.sum()),*np.percentile(b,(2.5,97.5)),n.sum())
for c,n in(('u','8K'),('r','4K')):
    X=R(c,'Og')
    if c=='u': print(n,'Ov / Og (floor)',ratio(X,R(c,'Ov'),lambda x,p:True))
    for a in('O4','O5','O6','O8'):
        P=R(c,'Oc' if (c,a)==('u','O5') else a);L=min(x['n'] for x in P.values() if x['full']);w=lambda t:(lambda x,p:p['task']==t);print(n,a,'/ Og',ratio(X,P,lambda x,p:True),'| maths',ratio(X,P,w('math')),'| puzzles',ratio(X,P,w('zebra')))
        if c=='u': print('    against new draws Ov',ratio(R(c,'Ov'),P,lambda x,p:True))
