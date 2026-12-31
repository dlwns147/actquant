"""read336b.py (host): four corners of step 336 on ONE window a text (lines all of U, C8, S8, K4, G wrote); rules frozen in mk336b.py, written before C8 and K4 were read"""
import json,numpy as np,tokenizers,mk318c as S,grade269 as G,brk304 as B
T=tokenizers.Tokenizer.from_file(G.D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');NI=100;I=[S.gen(i) for i in range(NI)];M=np.random.default_rng(0).multinomial(NI,[1/NI]*NI,20000);Y,E={},{}
q=lambda d:np.percentile(M@d/NI,[2.5,97.5]);ci=lambda d:f'{d.mean():+.2f} [{q(d)[0]:.2f}, {q(d)[1]:.2f}]'
for a,f in(('U','ucd318'),('C8','q179ku8G'),('S8','q179ks8G'),('K4','q179kk4G'),('G','q179kd1G')):
    o={int(r['rid'].split('_')[1]):r for r in map(json.loads,open(G.D+f'E-0194/b/{f}.jsonl'))};assert len(o)==NI;Y[a]=np.stack([G.one(*I[i],T.decode(o[i]['gen'][:10881])) for i in range(NI)]);E[a]=np.array([max(np.flatnonzero(Y[a][i,:,3]==0),default=-1)+1 for i in range(NI)]);print(a,'last line %d'%E[a].mean(),'form breaks',B.breaks(f))
e=np.min([E[a] for a in E],0);print('window: lines a text %d (min %d)'%(e.mean(),e.min()));R={a:np.array([100*(Y[a][i,:e[i],4]>0).mean() if e[i] else 0. for i in range(NI)]) for a in Y};F={a:np.array([100*(Y[a][i,:e[i],:4]>0).any(-1).mean() if e[i] else 0. for i in range(NI)]) for a in Y}
print('right %',{a:round(R[a].mean(),1) for a in R},'| fresh errors %',{a:round(F[a].mean(),2) for a in F})
for n,a,b in(('starting codes U - C8','U','C8'),('all cuts C8 - G','C8','G'),('KV cuts alone C8 - S8','C8','S8'),('state cuts alone C8 - K4','C8','K4'),('protect state S8 - G','S8','G'),('protect KV K4 - G','K4','G')): print(n,ci(R[a]-R[b]),'| fresh errors',ci(F[a]-F[b]))
X=(R['C8']-R['G'])-(R['S8']-R['G'])-(R['K4']-R['G']);p=R['C8']-R['G'];print('interaction (more recovered by both than the two apart)',ci(X))
print('FROZEN prize of the cuts:','UNDER 1.9, look at the starting codes' if q(p)[1]<1.9 else 'shown' if q(p)[0]>0 else 'open','| interaction:','YES, first' if q(X)[0]>0 and X.mean()>=p.mean()/2 else 'not shown')
