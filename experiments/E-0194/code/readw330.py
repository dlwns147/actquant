"""readw330.py (host): step 330, rule frozen in mkw330.py; written before any output (last verdict split in two on Codex's word, i23, 12-31 10:0x, before output). U = ucd318, G = q179kd1G, W = q179kw1G"""
import json,numpy as np,tokenizers,mk318c as S,grade269 as G,brk304 as B
T=tokenizers.Tokenizer.from_file(G.D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');NI=100;n=720;I=[S.gen(i) for i in range(NI)];M=np.random.default_rng(0).multinomial(NI,[1/NI]*NI,20000);A={};raw={}
q=lambda d:np.percentile(M@d/NI,[2.5,97.5]);ci=lambda d:f'{d.mean():+.2f} [{q(d)[0]:.2f}, {q(d)[1]:.2f}]'
for a,f in(('U','ucd318'),('G','q179kd1G'),('W','q179kw1G')):
    o={int(r['rid'].split('_')[1]):r for r in map(json.loads,open(G.D+f'E-0194/b/{f}.jsonl'))};assert len(o)==NI;raw[a]=o;Y=np.stack([G.one(*I[i],T.decode(o[i]['gen'])) for i in range(NI)]);E=np.array([max(np.flatnonzero(Y[i,:,3]==0),default=-1)+1 for i in range(NI)]);A[a]=Y,E
    print(a,'right %.1f'%(100*(Y[:,:,4]>0).mean()),'quarters',[round(100*(Y[:,s:s+180,4]>0).mean(),1) for s in range(0,n,180)],'ends %d %%'%(100*np.mean([bool(o[i].get('stopped')) for i in range(NI)])),'tokens %d last line %d'%(np.mean([len(o[i]['gen']) for i in range(NI)]),E.mean()),'form breaks',B.breaks(f))
r=lambda a:100*(A[a][0][:,:,4]>0).mean(1);right=lambda Y:Y[...,4]>0;fresh=lambda Y:(Y[...,:4]>0).any(-1)
def common(a,b,f): e=np.minimum(A[a][1],A[b][1]);h=lambda x,i:100*f(A[x][0][i,:e[i]]).mean() if e[i] else 0.;return np.array([h(a,i)-h(b,i) for i in range(NI)])
fd=[next((j for j,(x,y) in enumerate(zip(raw['W'][i]['gen'],raw['G'][i]['gen'])) if x!=y),-1) for i in range(NI)];print('first token where W and G differ: median %d, same text %d'%(np.median([x for x in fd if x>=0] or [0]),fd.count(-1)))
d=r('W')-r('G');print('W - G all lines',ci(d),'| common reach right',ci(common('W','G',right)),'fresh errors',ci(common('W','G',fresh)),'| U - G',ci(r('U')-r('G')),'U - W',ci(r('U')-r('W')))
print('FROZEN:','OUR HEAD PRICE SHOWS IN ANSWERS' if d.mean()<=-1.5 and q(d)[1]<0 else 'KL IS NOT A SUFFICIENT VERDICT' if d.mean()>=1.5 and q(d)[0]>0 else 'RETIRED here: our lead is under 1.5 points' if q(-d)[1]<1.5 else 'OPEN: a lead of 1.5 is neither shown nor excluded')
