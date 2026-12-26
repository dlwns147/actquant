"""split133.py (host): user 12-26 18:33: steps 115 and 123 (410 hard items, one seed) by how long the wholly uncompressed original needs (ref130, two seeds, cap 16,384; the later of its two runs). Post hoc split, bins fixed before (len130.py). Main bins: the whole text, answer included (partner p64); beside them: </think>. Arms against each other only"""
import sys,os,re,glob,json,numpy as np
A='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';od=A+'E-0194/b/results/';TK=('math','zebra')
rg=np.random.default_rng(0);J=lambda f:map(json.loads,open(f));sp=lambda p:{x['group']:x for f in sorted(glob.glob(A+'E-0191/specs/'+p)) for x in json.load(open(f))['rows']}
def nat(n):
    o={}
    for e in('','_e35'):
        for t in TK:
            f=od+f'pu_{n}_{t}{e}.jsonl'
            if os.path.exists(f): o.update({(t,u['id']):(u['value']>0,u['n_gen'],bool(u['hit_cap'])) for u in J(f)})
    return o
N=('AL','AS','AP','D7','E7','D8','DX','XL');S=sp('bd15AL_0?.json');I=sorted((x['meta']['task'],g) for g,x in S.items());assert len(I)==410;P={};F={};miss=[]
for a in N:
    f=od+('d115' if a[0]=='A' else f'd123_{a}')+'_forced.json';f=f.replace('d115_','d115c_') if a=='AP' else f;F[a]=json.load(open(f))['forced'].get(a) if os.path.exists(f) else None;P[a]=nat(('d15' if a[0]=='A' else 'd23')+a)
    if F[a] is None or set(P[a])!=set(I): miss.append((a,'not graded' if F[a] is None else f'{len(P[a])} natural texts'));continue
    Z=sp(f'd115_{a}_[0-9]*.json' if a[0]=='A' else f'd123_{a}_[0-9]*.json');Y=sp(f'bd{15 if a[0]=="A" else 23}{a}_0?.json')
    if {x['meta']['task']+'|'+g for g,x in Z.items()}!=set(F[a]): miss.append((a,f'forced answers {len(F[a])}, specs {len(Z)}'))
    if set(Y)!=set(S) or any(Y[g]['seed']!=S[g]['seed'] or Y[g]['prompt_ids']!=S[g]['prompt_ids'] for g in S): miss.append((a,'other items or seeds than AL'))
if miss: sys.exit(f'NOT COMPLETE, nothing is read: {miss}')
one=lambda n,k,f:F[n][k[0]+'|'+k[1]] if f and k[0]+'|'+k[1] in F[n] else 100.*(P[n][k][0] and P[n][k][1]<=8192 and not P[n][k][2]);q=lambda t:'%+.1f [%.1f, %.1f]'%t
print('texts with a forced answer',{a:len(F[a]) for a in N})

W=[{(r['meta']['task'],r['group']):r for r in J(A+f'E-0194/b/ref130_{k}.jsonl')} for k in(1,2)];assert all(set(w)==set(I) for w in W);TE=248069;INF=10**6
whole=lambda r:len(r['gen']) if r['stopped'] and TE in r['gen'] else INF
close=lambda r:r['gen'].index(TE)+1 if TE in r['gen'] else INF
print('original: whole text ended by 16,384, two seeds',[sum(whole(r)<INF for r in w.values()) for w in W],'closed',[sum(close(r)<INF for r in w.values()) for w in W])
v={(a,f):{k:one(a,k,f) for k in I} for a in N for f in(0,1)};ci=lambda d:q((d.mean(),*np.percentile(d[rg.integers(0,len(d),(10000,len(d)))].mean(1),(2.5,97.5))))
for bn,B in(('WHOLE TEXT',whole),('</think>',close)):
    b={k:max(B(w[k]) for w in W) for k in I}
    for nm,lo,hi in(('all',0,10**7),('by 4,096',0,4096),('4,096-8,192',4096,8192),('8,192-16,384',8192,16384),('not in 16,384',16384,10**7)):
        K=[k for k in I if lo<b[k]<=hi];g=lambda a,f:np.array([v[a,f][k] for k in K])
        if not K: print('##',bn,nm,0);continue
        print('##',bn,nm,len(K),'maths',sum(k[0]=='math' for k in K),'natural / enforced',' | '.join('%s %.1f / %.1f'%(a,g(a,0).mean(),g(a,1).mean()) for a in N))
        for x,y in(('AL','AS'),('AL','AP'),('AL','D7'),('D8','D7'),('DX','D7'),('XL','AL')): print('   %s - %s natural %s | enforced %s'%(x,y,*(ci(g(x,f)-g(y,f)) for f in(0,1))))
