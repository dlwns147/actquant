"""read399d.py kr1|kr6|main (host; step 399 d): the frozen reading of mk399d.py, written before any output of arm Of. Counters as read399c.py (720 lines, 100 texts, both arms cut at arm Og's last token); main cells from the graded side files side_q179{u60,u50,r50}{Og,Of}.json (ga399d.sh), items resampled inside cell x task, 95 %"""
import json,sys,numpy as np
mode=sys.argv[1]
if mode!='main':
    import tokenizers,mk318c as S,grade269 as G,mk179 as K9,verify179 as V
    T=tokenizers.Tokenizer.from_file(G.D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');NI,n=100,720;I=[S.gen(i) for i in range(NI)];W=np.random.default_rng(0).multinomial(NI,[1/NI]*NI,20000);Y,F,g={},{},{}
    y=json.load(open(f'{K9.SP}/q179{mode}Og.json'))['rows'];n0=[min(n for n,e in r['meta']['tab'])-len(r['prompt_ids']) for r in y];y=y[0];p,L=len(y['prompt_ids']),y['n_end'];N=min(L,max(V.walk(y['meta']['tab'],p,p+L,y['meta']['M'],False,True))-p+1)
    for a in('Of','Og'):
        o={int(r['rid'].split('_')[1]):r for r in map(json.loads,open(G.D+f'E-0194/b/q179{mode}{a}.jsonl'))};assert len(o)==NI,a;g[a]=[o[i]['gen'] for i in range(NI)];assert max(map(len,g[a]))<=N+1,(a,N)
        Y[a]=np.stack([G.one(*I[i],T.decode(g[a][i][:N])) for i in range(NI)]);F[a]=np.array([min(np.flatnonzero((Y[a][i,:,3]>0)|(Y[a][i,:,1]>0)),default=n) for i in range(NI)]);r=Y[a][:,:,4]>0
        print(a,'right of 720 %.1f'%(100*r.mean()),'by quarter',(100*r.reshape(NI,4,180).mean((0,2))).round(1).tolist(),'written %.1f'%(100*(Y[a][:,:,3]==0).mean()),'program lost (median line) %d'%np.median(F[a]),'tokens %d of %d'%(np.mean([len(x) for x in g[a]]),N))
    ci=lambda d:'%+.2f [%.2f, %.2f]'%(d.mean(),*np.percentile(W@d/NI,(2.5,97.5)))
    a,b='Of','Og';k=(Y[a][:,:,3]==0)&(Y[b][:,:,3]==0);d=np.array([100*((Y[a][i,k[i],4]>0).mean()-(Y[b][i,k[i],4]>0).mean()) if k[i].any() else 0. for i in range(NI)]);e=np.minimum(F[a],F[b]);z=lambda x:np.array([(Y[x][i,:e[i],0]>0).sum() for i in range(NI)]);x,v=z(a),z(b);q=100*(W@(x-v))/(W@e)
    D=100*((Y[a][:,:,4]>0).mean(1)-(Y[b][:,:,4]>0).mean(1));print('Of - Og all lines',ci(D),'| both wrote',ci(d),f'| recall slips a 100 {100*(x-v).sum()/e.sum():+.2f} [%.2f, %.2f]'%tuple(np.percentile(q,(2.5,97.5))),'| largest single text %.2f of the mean'%(D[np.abs(D).argmax()]/NI))
    l,h=np.percentile(W@D/NI,(2.5,97.5));l2=np.percentile(W@d/NI,2.5);print('first cut at token',min(n0),'| CONTENT here:',bool(D.mean()>=1.9 and l>0 and l2>0),'| upper end under 1.9:',bool(h<1.9));sys.exit()
B='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/';g=np.random.default_rng(0);C=('u60','u50','r50');R={(c,a):json.load(open(B+f'side_q179{c}{a}.json'))['rows'] for c in C for a in('Of','Og')}
def est(cells,tasks,f=lambda x:100*x['right'],keep=lambda p,q:True):
    X=[]
    for c in cells:
        P,Q=R[c,'Of'],R[c,'Og'];assert len(P)==400 and set(P)==set(Q),c
        for t in tasks:
            d={}
            for i in P:
                if P[i]['task']==t and keep(P[i],Q[i]): d.setdefault(i.split('#')[0],[]).append(f(P[i])-f(Q[i]))
            if d: X.append(np.array([np.mean(v) for v in d.values()]))
    n=sum(map(len,X));s=[sum(x[g.integers(len(x),size=len(x))].sum() for x in X)/n for _ in range(10000)];return sum(x.sum() for x in X)/n,*np.percentile(s,[2.5,97.5])
f=lambda v:'%+.2f [%.1f, %.1f]'%v;A=('math','zebra');M=lambda c,a,k,t=A:100*np.mean([x[k] for x in R[c,a].values() if x['task'] in t])
for c in C: print(c,{a:{'right':round(M(c,a,'right'),1),'maths':round(M(c,a,'right',('math',)),1),'puzzles':round(M(c,a,'right',('zebra',)),1),'ended':round(M(c,a,'stopped'),1),'tokens':int(np.mean([x['n'] for x in R[c,a].values()]))} for a in('Of','Og')},'Of - Og',f(est([c],A)),'maths',f(est([c],A[:1])),'puzzles',f(est([c],A[1:])))
w,p=est(C,A),est(C,A[1:]);print('POOLED',f(w),'| maths',f(est(C,A[:1])),'| puzzles',f(p),'| ended',f(est(C,A,lambda x:100*x['stopped'])),'| right where both ended',f(est(C,A,keep=lambda p,q:p['stopped'] and q['stopped'])))
fall=p[0]<=-3 and p[2]<0      # p193, before output: a fall on puzzles overrides SAFE
print('SAFE (lower end > -3 and no fall on puzzles)',bool(w[1]>-3 and not fall),'| PUZZLES FALL = NOT ADOPTED whatever else',bool(fall),'| ADOPT = CONTENT at a cap (read399d.py kr1, kr6) and SAFE')
for t in A:
    for c in C:
        H={r['rid'].split('_')[0]:min(n for n,_ in r['meta']['tab']) for r in json.load(open(f'/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/q179{c}Og0.json'))['rows']};print(t,c,'ended by the first cut / after it:',{a:[sum(x['stopped'] and (x['p']+x['n']<=H[i.split('#')[0]])==b for i,x in R[c,a].items() if x['task']==t) for b in(True,False)] for a in('Of','Og')})
