"""read370.py CAP(1|6) (host): step 370, rules frozen in mk370.py; 22:2x, before any O or X output was read: 'lines both wrote' leaves out lines either arm skipped (p180); arms O (no write correction) and X against N A H I on the counters, all lines, lines both wrote, recall slips before the first program failure of either arm (p176; missed line or wrong operation, grade269 columns 3 and 1)"""
import json,sys,numpy as np,tokenizers,mk318c as S,grade269 as G
c=sys.argv[1];T=tokenizers.Tokenizer.from_file(G.D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');NI=100;n=720;I=[S.gen(i) for i in range(NI)];W=np.random.default_rng(0).multinomial(NI,[1/NI]*NI,20000);Y,E,F={},{},{}
for a in 'OXGNAHI':
    o={int(r['rid'].split('_')[1]):r for r in map(json.loads,open(G.D+f'E-0194/b/q179kr{c}{a}.jsonl'))};assert len(o)==NI,a
    Y[a]=np.stack([G.one(*I[i],T.decode(o[i]['gen'])) for i in range(NI)]);E[a]=np.array([max(np.flatnonzero(Y[a][i,:,3]==0),default=-1)+1 for i in range(NI)]);F[a]=np.array([min(np.flatnonzero((Y[a][i,:,3]>0)|(Y[a][i,:,1]>0)),default=n) for i in range(NI)])
    print(a,'right of 720 %.1f'%(100*(Y[a][:,:,4]>0).mean()),'last line %d'%E[a].mean(),'texts whose program fails before their last line',int((F[a]<E[a]).sum()),'tokens %d'%np.mean([len(o[i]['gen']) for i in range(NI)]))
r=lambda a:100*(Y[a][:,:,4]>0).mean(1)
def both(a,b): k=(Y[a][:,:,3]==0)&(Y[b][:,:,3]==0);return np.array([100*((Y[a][i,k[i],4]>0).mean()-(Y[b][i,k[i],4]>0).mean()) if k[i].any() else 0. for i in range(NI)])   # lines that BOTH really wrote (p180: up to the earlier last line counted holes as wrong)
def slips(a,b): e=np.minimum(F[a],F[b]);z=lambda x:np.array([(Y[x][i,:e[i],0]>0).sum() for i in range(NI)]);return z(a),z(b),e
Z=(.625,99.375);ci=lambda d,z=Z:f'{d.mean():+.2f} [%.2f, %.2f]'%tuple(np.percentile(W@d/NI,z));lo=lambda d:np.percentile(W@d/NI,Z[0]);V={}
for m in 'OX':
    D={b:r(m)-r(b) for b in 'NAHI'};L={b:both(m,b) for b in 'NAHI'};best=min(D,key=lambda b:D[b].mean())
    for b in 'NAHI':
        x,y,e=slips(m,b);q=100*(W@(x-y))/(W@e);print(f'{m} - {b}: all lines {ci(D[b])} | lines both wrote {ci(L[b])} | recall slips before the first program failure {x.sum()} / {y.sum()} over {e.sum()} lines, a 100 lines {100*(x-y).sum()/e.sum():+.2f} [%.2f, %.2f]'%tuple(np.percentile(q,Z)))
        if b==best: s=np.percentile(q,Z[1])<0
    V[m]=(D[best].mean()>=2 and all(lo(d)>0 for d in D.values()),all(lo(d)>0 for d in L.values()),bool(s));print(m,'best rival',best,'| all lines, both wrote, slips:',V[m])
print('FROZEN:','(1) ALLOCATION carries content at one write rule' if all(V['O']) else '(2) our whole method only, not allocation alone' if all(V['X']) else '(3) no content lead at the rivals\' write rule')
print('X - O (the write correction) all',ci(r('X')-r('O'),(2.5,97.5)),'| both wrote',ci(both('X','O'),(2.5,97.5)),'; G - O all',ci(r('G')-r('O'),(2.5,97.5)),'| both wrote',ci(both('G','O'),(2.5,97.5)))
