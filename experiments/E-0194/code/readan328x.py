"""readan328x.py [ARM ..] (host): beside readan328.py, asked by p171 (1, 2), written 12-31 12:5x before any answer of SP or G2 was read. Descriptive, no verdict (109 / 100 items, one seed)
a  U's right answers: how many are no longer than the arm's planned reach (= did not need more memory), and what the arm did on them: right, cut by full memory, not ended by the class length, ended wrong; and items the arm alone gets
b  SP against G2 (and each against P4): items only one gets, parted by the winner's length: inside the OTHER's reach (another text, not more room) or beyond it (reach)
c  first token where SP's and G2's plans could read differently (first cut that is not the same) and first token where the two texts differ; right rates on items whose U text gets that far and on the rest"""
import json,sys,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';AR=sys.argv[1:] or ['P4','P5','P6'];MX=dict(zebra=16384,kor=8192);ld=lambda p:[json.loads(l) for l in open(D+p)];tk=lambda k:k.split('|')[0]
SP={a:{r['id']:r for r in json.load(open(D+f'E-0191/specs/an328_{a}.json'))['rows']} for a in AR};IT=list(SP[AR[0]]);gs=json.load(open(D+'E-0194/b/gate322_h1r7.score.json'));U={q['rid']:q for q in ld('E-0194/b/gate322_h1r7.jsonl')}
L={'U':{k:len(U[k]['gen']) for k in IT}};Y={'U':{k:bool(gs[k]>0 and U[k]['stopped'] and L['U'][k]<=MX[tk(k)]) for k in IT}};R={};O={}
for a in AR:
    O[a]={q['id']:q for q in ld(f'E-0194/b/an328_{a}.jsonl')};s=json.load(open(D+f'E-0194/b/an328_{a}.score.json'));Y[a]={k:s[k]>0 for k in IT};L[a]={k:len(O[a][k]['tokens']) for k in IT};R[a]={k:SP[a][k]['plan']['reach'] for k in IT}
for t in MX:
    I=[k for k in IT if tk(k)==t];print('==',t,len(I))
    for a in AR:
        u=[k for k in I if Y['U'][k]];f=[k for k in u if L['U'][k]<=R[a][k]];st=lambda K:dict(right=sum(Y[a][k] for k in K),full=sum(O[a][k]['reason']=='full' for k in K),length=sum(not O[a][k]['ended'] and O[a][k]['reason']!='full' for k in K),wrong=sum(bool(O[a][k]['ended']) and not Y[a][k] for k in K))
        b=[k for k in I if Y['U'][k] and Y[a][k]];r=np.array([L[a][k]/L['U'][k] for k in b]);print(f"{a}: U right {len(u)}, of them inside {a}'s reach {len(f)} -> {st(f)}; beyond {len(u)-len(f)}; {a} alone right {sum(Y[a][k] and not Y['U'][k] for k in I)}; length {a} / U where both right: median {np.median(r):.2f}, mean {r.mean():.2f}, U shorter on {(r>1).sum()} of {len(b)}")
    for a,b in [p for p in(('SP','G2'),('SP','P4'),('G2','P4')) if p[0] in AR and p[1] in AR]:
        q=lambda x,y:([k for k in I if Y[x][k] and not Y[y][k]]);w=lambda x,y:(len(q(x,y)),sum(L[x][k]<=R[y][k] for k in q(x,y)));print(f'{a} alone {w(a,b)[0]} (inside {b} reach {w(a,b)[1]}), {b} alone {w(b,a)[0]} (inside {a} reach {w(b,a)[1]}); not ended {a} {sum(not O[a][k]["ended"] for k in I)}, {b} {sum(not O[b][k]["ended"] for k in I)}; median reach {np.median([R[a][k] for k in I]):.0f}, {np.median([R[b][k] for k in I]):.0f}')
    if 'SP' in AR and 'G2' in AR:
        def fc(k):
            p,q=SP['SP'][k]['plan'],SP['G2'][k]['plan'];z=lambda x:{(tuple(e[1:]),e[0]) for e in x['ev']}
            if sorted(map(tuple,p['state']))!=sorted(map(tuple,q['state'])): return 0
            d=z(p)^z(q);return min(e[1] for e in d) if d else 10**9
        F={k:fc(k) for k in I};G={k:next((i for i,(x,y) in enumerate(zip(O['SP'][k]['tokens'],O['G2'][k]['tokens'])) if x!=y),min(L['SP'][k],L['G2'][k])) for k in I};print('first unlike cut, median and range',np.median(list(F.values())),min(F.values()),max(F.values()),'; first unlike token, median',np.median(list(G.values())),'; texts unlike BEFORE the first unlike cut (sampling or arithmetic, not the plan):',sum(G[k]<F[k] for k in I))
        for n,K in(('U text reaches it',[k for k in I if L['U'][k]>F[k]]),('does not',[k for k in I if L['U'][k]<=F[k]])): print('  ',n,len(K),{a:round(100*np.mean([Y[a][k] for k in K]),1) if K else None for a in ['U']+AR})
