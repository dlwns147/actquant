"""read399c.py (Og6 = Og at 60 slots, mk399c.py) from read399.py when | loss 1 | loss 6 (host): frozen reading of mk399.py. Lines and intervals as read388.py (right % of 720 lines, both wrote, recall slips before the first program failure of either). U = the uncompressed row of step 318. Every text is cut at arm Og's (when: Od's) last token first, so that Oz, which runs on, is read over the same tokens"""
import json,sys,numpy as np,tokenizers,mk318c as S,grade269 as G,mk179 as K9,verify179 as V
mode,c=(sys.argv[1:]+['1'])[:2];T=tokenizers.Tokenizer.from_file(G.D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');NI,n=100,720;I=[S.gen(i) for i in range(NI)];W=np.random.default_rng(0).multinomial(NI,[1/NI]*NI,20000);Y,F={},{}
A,ref=(['Oa','On','Od'],'kr1Od') if mode=='when' else(['Og6','Og','Ot','Oz','U'],f'kr{c}Og')
y=json.load(open(f'{K9.SP}/q179{ref}.json'))['rows'][0];p,L=len(y['prompt_ids']),y['n_end'];N=max(V.walk(y['meta']['tab'],p,p+L,y['meta']['M'],False,True))-p+1;N=min(N,L)
for a in A:
    f=G.D+('E-0194/b/ucd318.jsonl' if a=='U' else f'E-0194/b/q179kr{6 if a=="Oz" else c}{a}.jsonl');o={int(r['rid'].split('_')[1]):r for r in map(json.loads,open(f))};assert len(o)==NI,a;k=[len(o[i]['gen']) for i in range(NI)];assert a in('Oz','U') or max(k)<=N+1,(a,max(k),N)
    Y[a]=np.stack([G.one(*I[i],T.decode(o[i]['gen'][:N])) for i in range(NI)]);F[a]=np.array([min(np.flatnonzero((Y[a][i,:,3]>0)|(Y[a][i,:,1]>0)),default=n) for i in range(NI)]);r=Y[a][:,:,4]>0
    print(a,'right of 720 %.1f'%(100*r.mean()),'by quarter of lines',(100*r.reshape(NI,4,180).mean((0,2))).round(1).tolist(),'written %.1f'%(100*(Y[a][:,:,3]==0).mean()),'program lost (median line) %d'%np.median(F[a]),'tokens %d of at most %d'%(np.mean(np.minimum(k,N)),N))
if mode!='when':
    R=json.load(open(f'{K9.SP}/q179kr{c}Og6.json'))['rows'];n0=[min(n for n,e in r['meta']['tab'])-len(r['prompt_ids']) for r in R];g={a:{int(r['rid'].split('_')[1]):r['gen'] for r in map(json.loads,open(G.D+f'E-0194/b/q179kr{6 if a=="Oz" else c}{a}.jsonl'))} for a in('Og6','Ot','Oz')}
    print('texts equal to Og6 before the first cut (token %d):'%min(n0),{a:sum(g[a][i][:n0[i]]==g['Og6'][i][:n0[i]] for i in range(NI)) for a in('Ot','Oz')})
ci=lambda d:'%+.2f [%.2f, %.2f]'%(d.mean(),*np.percentile(W@d/NI,(2.5,97.5)))
for t,a,b in([('WHEN','Oa','On'),('WHICH','On','Od'),('sum','Oa','Od')] if mode=='when' else[('SLOTS 60 - 100, same arm','Og6','Og'),('KV','Ot','Og6'),('START: uncompressed (vLLM, other sample) -','U','Oz'),('all steps','Oz','Og6'),('left with state lowered only','Oz','Ot')]):
    k=(Y[a][:,:,3]==0)&(Y[b][:,:,3]==0);d=np.array([100*((Y[a][i,k[i],4]>0).mean()-(Y[b][i,k[i],4]>0).mean()) if k[i].any() else 0. for i in range(NI)]);e=np.minimum(F[a],F[b]);z=lambda x:np.array([(Y[x][i,:e[i],0]>0).sum() for i in range(NI)]);x,v=z(a),z(b);q=100*(W@(x-v))/(W@e)
    D=100*((Y[a][:,:,4]>0).mean(1)-(Y[b][:,:,4]>0).mean(1));print(f'{t}: {a} - {b} all lines',ci(D),'| both wrote',ci(d),f'| recall slips a 100 {100*(x-v).sum()/e.sum():+.2f} [%.2f, %.2f]'%tuple(np.percentile(q,(2.5,97.5))),'| largest single text %.2f of the mean'%(D[np.abs(D).argmax()]/NI))
