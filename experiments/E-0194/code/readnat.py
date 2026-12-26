"""readnat.py 133 | 134 (host): natural answers only, frozen readings of plan.md as changed 12-26 22:4x, written before any grade. Groups by the original's WHOLE text, later of its two runs"""
import json,os,sys,numpy as np
A='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';od=A+'E-0194/b/results/';TK=('math','zebra');TE=248069;rg=np.random.default_rng(0);J=lambda f:map(json.loads,open(f));st=sys.argv[1]
N,PR,n0={'133':(dict(E32='d13FA',DB7='d13FC',HX='d13FH'),(('E32','DB7'),('E32','HX'),('HX','DB7')),746),'134':(dict(E32='d13EA',W32='d13GW',D32='d13GD',D32e='d13EB',DB7='d13EC',HX='d13KC'),(('W32','D32'),('E32','W32'),('D32','DB7'),('W32','DB7'),('W32','HX')),634)}[st]
def nat(n):
    o={}
    for e in('','_e35'):
        for t in TK:
            f=od+f'pu_{n}_{t}{e}.jsonl'
            if os.path.exists(f): o.update({(t,u['id']):(u['value']>0,u['n_gen'],bool(u['hit_cap'])) for u in J(f)})
    return o
P={k:nat(a) for k,a in N.items()};I=sorted(P['E32']);assert len(I)==n0 and all(set(P[k])==set(I) for k in N),{k:len(P[k]) for k in N}
W=[]
for s in(0,1):
    w={}
    if st=='133':
        for r in('ref130','ref133'): w.update({(x['meta']['task'],x['group']):len(x['gen']) if x['stopped'] and TE in x['gen'] else 10**6 for x in J(A+f'E-0194/b/{r}_{s+1}.jsonl')})
    else:
        for t in TK: w.update({(t,r['id']):len(r['gen_ids']) if TE in r['gen_ids'] and len(r['gen_ids'])<16384 else 10**6 for r in J(od+f"rows_{('REF','REF2')[s]}_{t}.jsonl")})
    W.append(w)
B={k:max(w[k] for w in W) for k in I};end=lambda n,k:not P[n][k][2] and P[n][k][1]<=8192;one=lambda n,k:100.*(P[n][k][0] and end(n,k))
def ci(d): m=d[rg.integers(0,len(d),(10000,len(d)))].mean(1);return d.mean(),*np.percentile(m,(2.5,97.5))
q=lambda t:'%+.1f [%.1f, %.1f]'%t;R={}
for nm,h in(('all',lambda k:1),('original ends by 4,096',lambda k:B[k]<=4096),('4,096-8,192',lambda k:4096<B[k]<=8192),('8,192-16,384',lambda k:8192<B[k]<=16384),('not in 16,384',lambda k:B[k]>16384),('maths',lambda k:k[0]=='math'),('puzzles',lambda k:k[0]=='zebra')):
    K=[k for k in I if h(k)];print('##',nm,len(K),'right / ended:',' | '.join('%s %.1f / %.1f'%(n,np.mean([one(n,k) for k in K]),100*np.mean([end(n,k) for k in K])) for n in N))
    for x,y in PR:
        bo=[k for k in K if end(x,k) and end(y,k)];R[nm,x,y]=ci(np.array([one(x,k)-one(y,k) for k in K]));print('   %s - %s %s | both ended %d: right %d / %d'%(x,y,q(R[nm,x,y]),len(bo),sum(one(x,k)>0 for k in bo),sum(one(y,k)>0 for k in bo)))
if st=='133': r=R['all','E32','DB7'];print('FROZEN 133:','CONFIRMED' if r[1]>0 else 'REFUTED' if r[2]<0 or r[0]<2 else 'OPEN')
else:
    print('FROZEN 134: ERROR EARNS IT',R['all','W32','D32'][1]>0,'| WEIGHTS EARN IT',R['all','E32','W32'][1]>0);v=lambda n:np.array([one(n,k) for k in I]);print('interaction',q(ci(v('E32')-v('D32e')-v('W32')+v('D32'))))
