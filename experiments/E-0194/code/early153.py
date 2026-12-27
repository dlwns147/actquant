"""early153.py [ARM=file..] (host): N8, right by each item's first KV lowering in JK (one deadline for all arms, partner p79), and at the limit; pairs over items with both seeds. Arms on file by default; add e.g. KAr=d53bKAr"""
import json,random,sys,os,glob,statistics as S,mk144 as Z
N=dict(K='d40bK',JK='d44bJK',JKA='d49bJA',KA='d49bKA');N.update(a.split('=') for a in sys.argv[1:]);E=Z.E+'results/pu_'
V={a:{y['id']:y for t in('math','zebra') for y in map(json.loads,open(E+f'{n}_{t}.jsonl'))} for a,n in N.items()};L={}
for f in sorted(glob.glob(Z.R+'bd44bJK_[0-9][0-9].json')):
    for x in json.load(open(f))['rows']: p=len(x['prompt_ids']);F=Z.simJ('HjK',p,p+x['n_end'],x['meta']['M']);L[x['group']+'#'+x['rid'][-1]]=next(n-p for n,v in F.items() if v[0][1])
for a in V: assert set(V[a])==set(L),a
IT=sorted({k[:-2] for k in L});ok=lambda a,k,e:float(V[a][k]['value']>0 and not V[a][k]['hit_cap'] and (not e or V[a][k]['n_gen']<=L[k]))
print('deadline median',S.median(L.values()));random.seed(0);B=[random.choices(IT,k=len(IT)) for _ in range(4000)]
for a in V: print(a,'by the deadline',sum(ok(a,k,1) for k in L),'at the limit',sum(ok(a,k,0) for k in L),'of',len(L))
for a,b in [('JKA','KA'),('JKA','JK'),('JKA','K'),('KA','K'),('JK','K')]+[q for c in V if c not in('K','JK','JKA','KA') for q in(('JKA',c),(c,'KA'),(c,'K'))]:
    for e in(1,0):
        d={i:sum(ok(a,i+'#'+s,e)-ok(b,i+'#'+s,e) for s in '12')/2 for i in IT};q=sorted(100*sum(d[i] for i in w)/len(w) for w in B);print(f"{a} - {b} {'by the deadline' if e else 'at the limit'} {100*sum(d.values())/len(d):+.1f} [{q[100]:.1f}, {q[3899]:.1f}]")
