import json,collections
B='/SSD/actquant_rloop/E-0194/b/results/';L=lambda a,t,s='':{u['id']:u for u in map(json.loads,open(B+f'pu_{a}_{t}{s}.jsonl'))}
import os
def get(a):
    U={}
    for t in('math','zebra'):
        U.update({(t,k):u for k,u in L(a,t).items()})
        if os.path.exists(B+f'pu_{a}_{t}_e35.jsonl'): U.update({(t,k):u for k,u in L(a,t,'_e35').items()})
    return U
def st(u): return 'right' if u['value']>0 else 'cut' if u['hit_cap'] else 'unparsed' if not u.get('parsed',True) else 'wrong'
A={a:get(a) for a in('HC','DBX','DB7v','D22','F0','F1')}
for a in A:
    if a=='HC': continue
    for t in('math','zebra'):
        K=[k for k in A['HC'] if k[0]==t];c=collections.Counter((st(A['HC'][k]),st(A[a][k])) for k in K);print(a,t,'HC -> arm where they differ',{f'{x}>{y}':n for (x,y),n in sorted(c.items()) if x!=y})
        if t=='zebra':
            for lo,hi in((0,3000),(3000,6000),(6000,16385)):
                k2=[k for k in K if lo<=A['HC'][k]['n_gen']<hi];print('   HC length',lo,hi,len(k2),'HC %.1f arm %.1f'%tuple(100*sum(A[x][k]['value']>0 for k in k2)/len(k2) for x in('HC',a)))
