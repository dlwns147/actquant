"""read399z.py (host): frozen reading of mk399z.py; lines and intervals as read399.py, all cut at 10,881 tokens; carriers (rid 900..) left out"""
import json,sys,numpy as np,tokenizers,mk318c as S,grade269 as G,mk179 as K9,verify179 as V
mode,c=(sys.argv[1:]+['1'])[:2];T=tokenizers.Tokenizer.from_file(G.D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');NI,n=100,720;I=[S.gen(i) for i in range(NI)];W=np.random.default_rng(0).multinomial(NI,[1/NI]*NI,20000);Y,F={},{}
A,ref=(['Oa','On','Od'],'kr1Od') if mode=='when' else(['Z1','Oz','E1','Z9','EX','U','U2'],'kr1Od')
y=json.load(open(f'{K9.SP}/q179{ref}.json'))['rows'][0];p,L=len(y['prompt_ids']),y['n_end'];N=max(V.walk(y['meta']['tab'],p,p+L,y['meta']['M'],False,True))-p+1;N=10881
for a in A:
    f=G.D+('E-0194/b/ucd318.jsonl' if a=='U' else 'E-0194/b/ucd318s2.jsonl' if a=='U2' else f'E-0194/b/q179kw{a}.jsonl' if a in('Z1','Z9','E1','EX') else f'E-0194/b/q179kr{6 if a=="Oz" else c}{a}.jsonl');o={int(r['rid'].split('_')[1]):r for r in map(json.loads,open(f)) if int(r['rid'].split('_')[1])<900};assert len(o)==NI,a;k=[len(o[i]['gen']) for i in range(NI)];assert True
    Y[a]=np.stack([G.one(*I[i],T.decode(o[i]['gen'][:N])) for i in range(NI)]);F[a]=np.array([min(np.flatnonzero((Y[a][i,:,3]>0)|(Y[a][i,:,1]>0)),default=n) for i in range(NI)]);r=Y[a][:,:,4]>0
    print(a,'right of 720 %.1f'%(100*r.mean()),'by quarter of lines',(100*r.reshape(NI,4,180).mean((0,2))).round(1).tolist(),'written %.1f'%(100*(Y[a][:,:,3]==0).mean()),'program lost (median line) %d'%np.median(F[a]),'tokens %d of at most %d'%(np.mean(np.minimum(k,N)),N))
ci=lambda d:'%+.2f [%.2f, %.2f]'%(d.mean(),*np.percentile(W@d/NI,(2.5,97.5)))
for t,a,b in(('WRITE RULE','Z9','Z1'),('KV','E1','Z1'),('ALL','EX','Z1'),('LEFT AFTER THE RULE','EX','Z9'),('duplicate','Z1','Oz'),('engine and sample','U','EX'),('engine and sample','U2','EX')):
    k=(Y[a][:,:,3]==0)&(Y[b][:,:,3]==0);d=np.array([100*((Y[a][i,k[i],4]>0).mean()-(Y[b][i,k[i],4]>0).mean()) if k[i].any() else 0. for i in range(NI)]);e=np.minimum(F[a],F[b]);z=lambda x:np.array([(Y[x][i,:e[i],0]>0).sum() for i in range(NI)]);x,v=z(a),z(b);q=100*(W@(x-v))/(W@e)
    D=100*((Y[a][:,:,4]>0).mean(1)-(Y[b][:,:,4]>0).mean(1));print(f'{t}: {a} - {b} all lines',ci(D),'| both wrote',ci(d),f'| recall slips a 100 {100*(x-v).sum()/e.sum():+.2f} [%.2f, %.2f]'%tuple(np.percentile(q,(2.5,97.5))),'| largest single text %.2f of the mean'%(D[np.abs(D).argmax()]/NI))
