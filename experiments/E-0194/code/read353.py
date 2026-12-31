"""read353.py (host): step 353 counters, rule frozen in mk353.py; written before output. G2, H2 = prompt read with exact KV"""
import json,numpy as np,tokenizers,mk318c as S,grade269 as G,brk304 as B
T=tokenizers.Tokenizer.from_file(G.D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');NI=100;n=720;I=[S.gen(i) for i in range(NI)];W=np.random.default_rng(0).multinomial(NI,[1/NI]*NI,20000);Y,E={},{}
for a,f in(('U','ucd318'),('G','q179kd1G'),('H','q179kd1H'),('G2','q179kp1G'),('H2','q179kp1H')):
    o={int(r['rid'].split('_')[1]):r for r in map(json.loads,open(G.D+f'E-0194/b/{f}.jsonl'))};assert len(o)==NI;Y[a]=np.stack([G.one(*I[i],T.decode(o[i]['gen'])) for i in range(NI)]);E[a]=np.array([max(np.flatnonzero(Y[a][i,:,3]==0),default=-1)+1 for i in range(NI)]);R=(Y[a][:,:,4]>0)
    print(a,'right of 720 %.1f'%(100*R.mean()),'quarters',[round(float(100*R[:,s:s+180].mean()),1) for s in range(0,n,180)],'tokens %d'%np.mean([len(o[i]['gen']) for i in range(NI)]),'last line %d'%E[a].mean(),'form breaks',B.breaks(f))
r=lambda a:100*(Y[a][:,:,4]>0).mean(1)
def c(a,b,k=4): e=np.minimum(E[a],E[b]);h=lambda x,i:100*((Y[x][i,:e[i],4]>0) if k==4 else (Y[x][i,:e[i],:4]>0).any(-1)).mean() if e[i] else 0.;return np.array([h(a,i)-h(b,i) for i in range(NI)])
ci=lambda d,z=(2.5,97.5):f'{d.mean():+.2f} [%.2f, %.2f]'%tuple(np.percentile(W@d/NI,z))
for a in 'GH': print(f'{a}: exact prompt - coded prompt, all lines',ci(r(a+'2')-r(a)),'| lines both wrote',ci(c(a+'2',a)))
print('G - H old',ci(r('G')-r('H')),'| new',ci(r('G2')-r('H2')),'| new, lines both wrote',ci(c('G2','H2')));d=(r('G2')-r('H2'))-(r('G')-r('H'));lo,hi=np.percentile(W@d/NI,[2.5,97.5]);print('FROZEN (1) change of the lead',ci(d),'-> MEASURE AGAIN' if abs(d.mean())>=1.5 and lo*hi>0 else '-> tables stand, limit told')
