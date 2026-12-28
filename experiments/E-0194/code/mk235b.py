"""mk235b.py (host): step 235 (b), the paired replay (refill234.py) of R's own whole texts of step 235 (a) under the twelve cuts; specs q179c50V_k1 .. k8, 19 rows a text (R, N = R again, seventeen cuts), whole groups of 19 in 95 slots. Texts: closed, ended by themselves, 2,560 to 12,288 new tokens; right or wrong is not looked at"""
import json
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';SP=D+'E-0191/specs/q179c50V_';TE=248069;g={}
for l in open(D+'E-0194/b/q179c50V_jR1.jsonl'):
    x=json.loads(l);q=x['gen']
    if x['stopped'] and TE in q and 2560<len(q)<=12288: g[x['group']]=q
S={a:json.load(open(SP+f'j{a}1.json')) for a in 'RAWGQPVDFCJKLSTUYZ'};h0={k:v for k,v in S['R'].items() if k not in('rows','mf')};by={a:{x['group']:x for x in d['rows']} for a,d in S.items()};G=sorted(g.items(),key=lambda t:-len(t[1]))
for k in range(8):
    R=[]
    for n,(q,h) in enumerate(G[k::8]):
        p=len(by['R'][q]['prompt_ids']);N=len(h);last=(p+N-1)//128*128
        for a in 'RNAWGQPVDFCJKLSTUYZ':
            x=by['R' if a=='N' else a][q];m=dict(x['meta']);E={}
            if a not in 'RN': t0=m['tab'][0];assert t0[0]<last;E[t0[0]]={'v':t0[1]['v']}
            E.setdefault(last,{})['l']=[['K',0,0,3]];m.update(tab=[[t,E[t]] for t in sorted(E)],last=p+N,arm='s235k'+a,by='step 235b',ref=int(a=='R'),len0=N+n/1000);R.append(dict(x,rid=f'{q}_234{a}#1',hist=h,t_b=N,n_end=N,meta=m))
    json.dump(dict(h0,mf=min(len(R),95),rows=R),open(SP+f'k{k+1}.json','w'));print(k+1,len(R)//19,'texts',sum(r['n_end'] for r in R))
