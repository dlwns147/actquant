"""score132b.py = score132.py + (partner p64, before any output) groups by the original's WHOLE text and the split of each natural gap into "one text did not end" and "both ended"; frozen verdict unchanged. score132.py (host): step 132, frozen reading of plan.md, written before any output: E32 (EA) against its plain-error twin (EB), DB7 (EC), HX1017 (KC), I7 (KI) on 634 items; natural first, in bins of the uncompressed original's own length (later close of its two runs)"""
import json,os,glob,numpy as np
A='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';od=A+'E-0194/b/results/';TK=('math','zebra');TE=248069;cl=[];wh=[];rg=np.random.default_rng(0)
for n in('REF','REF2'):
    o={};o2={}
    for t in TK:
        for r in map(json.loads,open(od+f'rows_{n}_{t}.jsonl')): g=r['gen_ids'];o[t,r['id']]=g.index(TE)+1 if TE in g else 10**6;o2[t,r['id']]=len(g) if TE in g and len(g)<16384 else 10**6
    cl.append(o);wh.append(o2)
L=lambda f:json.load(open(od+f))['forced'];F13=L('d113_forced.json');F=dict(E32=F13.get('EA'),D32e=F13.get('EB'),DB7=F13.get('EC'),HX=F13['KC'],I7=L('d109x_forced.json')['KI']);assert all(F.values()),('not graded',[k for k in F if not F[k]])
def nat(n):
    o={}
    for e in('','_e35'):
        for t in TK:
            f=od+f'pu_{n}_{t}{e}.jsonl'
            if os.path.exists(f): o.update({(t,u['id']):(u['value']>0,u['n_gen'],bool(u['hit_cap'])) for u in map(json.loads,open(f))})
    return o
P={k:nat(n) for k,n in dict(E32='d13EA',D32e='d13EB',DB7='d13EC',HX='d13KC',I7='d9KI').items()};I0=sorted(P['HX']);assert len(I0)==634 and all(set(P[k])==set(I0) for k in P) and set(I0)==set(cl[0])
one=lambda n,k,f:F[n][k[0]+'|'+k[1]] if f and k[0]+'|'+k[1] in F[n] else 100.*(P[n][k][0] and P[n][k][1]<=8192 and not P[n][k][2]);b=lambda k:max(c[k] for c in cl);R={}
def ci(d): m=d[rg.integers(0,len(d),(10000,len(d)))].mean(1);return d.mean(),*np.percentile(m,(2.5,97.5))
q=lambda t:'%+.1f [%.1f, %.1f]'%t
for nm,h in(('all',lambda k:1),('original closes by 4,096',lambda k:b(k)<=4096),('by 8,192',lambda k:4096<b(k)<=8192),('later or not',lambda k:b(k)>8192),('maths',lambda k:k[0]=='math'),('puzzles',lambda k:k[0]=='zebra')):
    I=[k for k in I0 if h(k)];v={(n,f):np.array([one(n,k,f) for k in I]) for n in P for f in(0,1)};print('##',nm,len(I),'| natural / enforced / ended by 8,192:',' | '.join('%s %.1f / %.1f / %.1f'%(n,v[n,0].mean(),v[n,1].mean(),100*np.mean([not P[n][k][2] and P[n][k][1]<=8192 for k in I])) for n in P))
    for x,y in(('E32','D32e'),('E32','DB7'),('E32','HX'),('D32e','DB7'),('E32','I7')): R[nm,x,y]=[ci(v[x,f]-v[y,f]) for f in(0,1)];print('   %s - %s natural %s | enforced %s'%(x,y,*map(q,R[nm,x,y])))
g=lambda x,y:R['all',x,y];z=lambda x,y:g(x,y)[0][1]>0 and g(x,y)[1][2]>0
print('FROZEN: OUR ERROR PAYS:',z('E32','D32e'),'| REACHES THE HAND-MADE PLAN:',g('E32','HX')[0][1]>-3,'| BEATS THE PUBLISHED PLAN:',z('E32','DB7'))

B=lambda k:max(w[k] for w in wh);end=lambda n,k:not P[n][k][2] and P[n][k][1]<=8192
print('\nBY THE WHOLE TEXT OF THE ORIGINAL (main groups); net items won naturally = one text did not end + both ended')
for nm,h in(('all',lambda k:1),('by 4,096',lambda k:B(k)<=4096),('4,096-8,192',lambda k:4096<B(k)<=8192),('8,192-16,384',lambda k:8192<B(k)<=16384),('not in 16,384',lambda k:B(k)>16384)):
    I=[k for k in I0 if h(k)];print('##',nm,len(I),' | '.join('%s %.1f / %.1f'%(n,*(np.mean([one(n,k,f) for k in I]) for f in(0,1))) for n in P))
    for x,y in(('E32','D32e'),('E32','DB7'),('E32','HX'),('D32e','DB7'),('HX','I7')):
        d={k:(one(x,k,0)-one(y,k,0))/100 for k in I};bo=[k for k in I if end(x,k) and end(y,k)];print('   %s - %s natural %s | enforced %s | net items %+d = %+d + %+d'%(x,y,*(q(ci(np.array([one(x,k,f)-one(y,k,f) for k in I]))) for f in(0,1)),sum(d.values()),sum(d.values())-sum(d[k] for k in bo),sum(d[k] for k in bo)))
