"""read336.py (host): step 336, rules frozen in mk336.py; written before any output"""
import json,numpy as np,tokenizers,mk318c as S,grade269 as G,brk304 as B
T=tokenizers.Tokenizer.from_file(G.D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');NI=100;n=720;I=[S.gen(i) for i in range(NI)];M=np.random.default_rng(0).multinomial(NI,[1/NI]*NI,20000);A={};raw={}
q=lambda d:np.percentile(M@d/NI,[2.5,97.5]);ci=lambda d:f'{d.mean():+.2f} [{q(d)[0]:.2f}, {q(d)[1]:.2f}]'
for a,f in(('U','ucd318'),('G','q179kd1G'),('S8','q179ks8G'),('K4','q179kk4G')):
    o={int(r['rid'].split('_')[1]):r for r in map(json.loads,open(G.D+f'E-0194/b/{f}.jsonl'))};assert len(o)==NI;raw[a]=o;Y=np.stack([G.one(*I[i],T.decode(o[i]['gen'][:10881])) for i in range(NI)]);E=np.array([max(np.flatnonzero(Y[i,:,3]==0),default=-1)+1 for i in range(NI)]);A[a]=Y,E
    print(a,'right of 720 %.1f'%(100*(Y[:,:,4]>0).mean()),'quarters',[round(100*(Y[:,s:s+180,4]>0).mean(),1) for s in range(0,n,180)],'last line %d'%E.mean(),'form breaks',B.breaks(f))
right=lambda Y:Y[...,4]>0;fresh=lambda Y:(Y[...,:4]>0).any(-1);r=lambda a:100*right(A[a][0]).mean(1)
def common(a,b,f): e=np.minimum(A[a][1],A[b][1]);h=lambda x,i:100*f(A[x][0][i,:e[i]]).mean() if e[i] else 0.;return np.array([h(a,i)-h(b,i) for i in range(NI)])
V={}
for a in('U','S8','K4'):
    c=common(a,'G',right);V[a]=c;fd=[next((j for j,(x,y) in enumerate(zip(raw[a][i]['gen'],raw['G'][i]['gen'])) if x!=y),-1) for i in range(NI)];print(f'{a} - G common lines',ci(c),'| all lines',ci(r(a)-r('G')),'| fresh errors',ci(common(a,'G',fresh)),'| first unlike token median %d'%np.median(fd))
print('K4 - S8',ci(common('K4','S8',right)),'| parts add? S8 + K4 against U:',ci(V['S8']+V['K4']-V['U']))
for a in('K4','S8'): print('FROZEN',a,'LEVER' if V[a].mean()>=1.9 and q(V[a])[0]>0 else 'under 1.5' if q(V[a])[1]<1.5 else 'open')
