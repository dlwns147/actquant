"""read355.py CAP(1|6) (host): step 355 counters, rules frozen in mk355.py; written 12-31 17:15 before any kr output. new = kr{c}*, old = kd{c}*; at .50 also kp1G, kp1H (KV exact, state coded a piece; step 353): splits the two prompt rules (p175)"""
import json,sys,numpy as np,tokenizers,mk318c as S,grade269 as G,brk304 as B
c=sys.argv[1];T=tokenizers.Tokenizer.from_file(G.D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');NI=100;n=720;I=[S.gen(i) for i in range(NI)];W=np.random.default_rng(0).multinomial(NI,[1/NI]*NI,20000);Y,E={},{}
F=[('U','ucd318')]+[(a+k,f'q179{p}{c}{a}') for k,p in(('','kr'),('o','kd')) for a in 'GNAHI']+([('Gp','q179kp1G'),('Hp','q179kp1H')] if c=='1' else [])
for a,f in F:
    o={int(r['rid'].split('_')[1]):r for r in map(json.loads,open(G.D+f'E-0194/b/{f}.jsonl'))};assert len(o)==NI,f;Y[a]=np.stack([G.one(*I[i],T.decode(o[i]['gen'])) for i in range(NI)]);E[a]=np.array([max(np.flatnonzero(Y[a][i,:,3]==0),default=-1)+1 for i in range(NI)]);R=(Y[a][:,:,4]>0)
    print(a,f,'right of 720 %.1f'%(100*R.mean()),'quarters',[round(float(100*R[:,s:s+180].mean()),1) for s in range(0,n,180)],'tokens %d'%np.mean([len(o[i]['gen']) for i in range(NI)]),'last line %d'%E[a].mean(),'form breaks',B.breaks(f))
r=lambda a:100*(Y[a][:,:,4]>0).mean(1)
def C(a,b,k=4): e=np.minimum(E[a],E[b]);h=lambda x,i:100*((Y[x][i,:e[i],4]>0) if k==4 else (Y[x][i,:e[i],:4]>0).any(-1)).mean() if e[i] else 0.;return np.array([h(a,i)-h(b,i) for i in range(NI)])
ci=lambda d,z=(2.5,97.5):f'{d.mean():+.2f} [%.2f, %.2f]'%tuple(np.percentile(W@d/NI,z))
Z=(.625,99.375) # four rivals at once, as read340.py
D={a:r('G')-r(a) for a in 'NAHI'};L={a:C('G',a) for a in 'NAHI'}
for a in D: print(f'G - {a} all lines',ci(D[a],Z),'| lines both wrote',ci(L[a],Z),'fresh errors',ci(C('G',a,0),Z))
print('U - G lines both wrote',ci(C('U','G')));b=min(D,key=lambda a:D[a].mean());bo=min('NAHI',key=lambda a:(r('Go')-r(a+'o')).mean());lo=np.percentile(W@D[b]/NI,Z)[0]
print('FROZEN (1) best rival',b,'LEAD SHOWN' if all(np.percentile(W@D[a]/NI,Z)[0]>0 for a in D) else 'NO LEAD SHOWN','| lines both wrote',ci(L[min(L,key=lambda a:L[a].mean())],Z))
print('FROZEN (2) lead new - old, best rival each',ci((r('G')-r(b))-(r('Go')-r(bo+'o'))),'same rival',ci((r('G')-r(b))-(r('Go')-r(b+'o'))))
for a in 'GNAHI': print(a,'new - old all',ci(r(a)-r(a+'o')),'both wrote',ci(C(a,a+'o')))
if c=='1':
    for a in 'GH': print(a,'KV exact alone - old',ci(r(a+'p')-r(a+'o')),'| state exact on top',ci(r(a)-r(a+'p')))
