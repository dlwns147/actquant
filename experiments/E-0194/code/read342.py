"""read340.py (host): step 342, rule frozen in mk342.py; written before output"""
import json,numpy as np,tokenizers,mk318c as S,grade269 as G,brk304 as B
T=tokenizers.Tokenizer.from_file(G.D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');NI=100;n=720;I=[S.gen(i) for i in range(NI)];W=np.random.default_rng(0).multinomial(NI,[1/NI]*NI,20000);Y,E={},{}
for a,f in(('U','ucd318'),('G','q179kd6G'),('N','q179kd6N'),('A','q179kd6A'),('H','q179kd6H'),('I','q179kd6I')):
    o={int(r['rid'].split('_')[1]):r for r in map(json.loads,open(G.D+f'E-0194/b/{f}.jsonl'))};assert len(o)==NI;Y[a]=np.stack([G.one(*I[i],T.decode(o[i]['gen'])) for i in range(NI)]);E[a]=np.array([max(np.flatnonzero(Y[a][i,:,3]==0),default=-1)+1 for i in range(NI)]);R=(Y[a][:,:,4]>0)
    print(a,'right of 720 %.1f'%(100*R.mean()),'quarters',[round(float(100*R[:,s:s+180].mean()),1) for s in range(0,n,180)],'tokens %d'%np.mean([len(o[i]['gen']) for i in range(NI)]),'last line %d'%E[a].mean(),'form breaks',B.breaks(f))
r=lambda a:100*(Y[a][:,:,4]>0).mean(1)
def c(a,b,k=4): e=np.minimum(E[a],E[b]);h=lambda x,i:100*((Y[x][i,:e[i],4]>0) if k==4 else (Y[x][i,:e[i],:4]>0).any(-1)).mean() if e[i] else 0.;return np.array([h(a,i)-h(b,i) for i in range(NI)])
ci=lambda d,z=(1.25,98.75):f'{d.mean():+.2f} [%.2f, %.2f]'%tuple(np.percentile(W@d/NI,z))
D={}
for a in 'NAHI': D[a]=r('G')-r(a);print(f'G - {a} all lines',ci(D[a]),'| lines both wrote',ci(c('G',a)),'fresh errors',ci(c('G',a,0)),'|| U - it, lines both wrote',ci(c('U',a)))
print('U - G lines both wrote',ci(c('U','G')));b=min(D,key=lambda a:D[a].mean());print('FROZEN best rival',b,'LEAD SHOWN' if all(np.percentile(W@D[a]/NI,1.25)>0 for a in D) else 'not shown over all four')
