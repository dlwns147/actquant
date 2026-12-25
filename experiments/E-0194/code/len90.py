"""len90.py (host): step 87's records split by the length of the uncompressed original's own thinking (mean rank over its two runs). Post hoc, no GPU. The original is not compared here on bins it defines (selection); plans against each other only."""
import os,sys,json,numpy as np
s87=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'score87.py')).read();src=s87[s87.index('import sys'):s87.index('Z=[(')]
sys.argv=['x','read'];exec(src)
TE=248069;cl=[]
for n in('REF','REF2'):
    o={}
    for t in('math','zebra'):
        for r in map(json.loads,open(f'{od}/rows_{n}_{t}.jsonl')): g=r['gen_ids'];o[t,r['id']]=g.index(TE)+1 if TE in g else 10**6
    cl.append(o)
b=lambda k:max(cl[0][k],cl[1][k]);print('share of original runs still thinking at 8192 / 16384:',{t:[round(100*np.mean([o[k]>T for o in cl for k in I0 if k[0]==t]),1) for T in(8192,16384)] for t in('math','zebra')},'all',[round(100*np.mean([o[k]>T for o in cl for k in I0]),1) for T in(8192,16384)])
for nm,lo,hi in(('both runs closed by 4096',0,4096),('by 8192',4096,8192),('by 16384',8192,16384),('not in both',16384,10**7)):
    I=[k for k in I0 if lo<b(k)<=hi];print('##',nm,len(I),'maths',sum(k[0]=='math' for k in I),'|',' | '.join('%s %.1f %.1f %.1f'%(a,V(z,I).mean(),V(z,I,16384).mean(),V(z,I,force=True).mean()) for a,z in AR.items()))
    for x,p,q_ in(('HX-DB7',('RSR',),('DBR',)),('HC-HX',AR['HC'],AR['HX'])): print('   ',x,'natural 8K',q(c(V(p,I)-V(q_,I))),'natural 16K',q(c(V(p,I,16384)-V(q_,I,16384))),'deadline',q(c(V(p,I,force=True)-V(q_,I,force=True))))
print('\nFP16 STATE (4-bit weights, KV 3 bit, one seed, natural only) beside one seed of each');G={}
for t in('math','zebra'):
    for u in map(json.loads,open(A+f'E-0187/results/pu_EE_{t}.jsonl')): G[t,u['id']]=(u['value']>0,u['n_gen'],bool(u['hit_cap']))
P['EE']=G;assert set(G)==set(I0)
for t in('all','math','zebra'):
  for nm,lo,hi in(('any',0,10**7),('<=8192',0,8192),('8192-16384',8192,16384),('not in both',16384,10**7)):
    I=[k for k in I0 if lo<b(k)<=hi and t in('all',k[0])]
    if I: print(t,nm,len(I),'| by 8K / 16K:',' | '.join('%s %.1f / %.1f'%(n,V((n,),I).mean(),V((n,),I,16384).mean()) for n in('REF','EE','HC','RSR','DBR')),'| 8K: EE-REF',q(c(V(('EE',),I)-V(('REF','REF2'),I))),'RSR-EE',q(c(V(('RSR',),I)-V(('EE',),I))),'DBR-EE',q(c(V(('DBR',),I)-V(('EE',),I))))
