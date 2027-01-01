"""read405.py (host): frozen reading of mk405.py; lines, slips and intervals as read399z.py, all cut at 10,881 tokens; carriers (rid 900..) left out"""
import json,numpy as np,tokenizers,mk318c as S,grade269 as G
T=tokenizers.Tokenizer.from_file(G.D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');NI,n,N=100,720,10881;I=[S.gen(i) for i in range(NI)];W=np.random.default_rng(0).multinomial(NI,[1/NI]*NI,20000);Y,F={},{}
for a in('Z1','R1','Z9'):
    o={int(r['rid'].split('_')[1]):r for r in map(json.loads,open(G.D+f'E-0194/b/q179kw{a}.jsonl')) if int(r['rid'].split('_')[1])<900};assert len(o)==NI,a;k=[len(o[i]['gen']) for i in range(NI)]
    Y[a]=np.stack([G.one(*I[i],T.decode(o[i]['gen'][:N])) for i in range(NI)]);F[a]=np.array([min(np.flatnonzero((Y[a][i,:,3]>0)|(Y[a][i,:,1]>0)),default=n) for i in range(NI)]);r=Y[a][:,:,4]>0
    print(a,'right of 720 %.1f'%(100*r.mean()),'by quarter of lines',(100*r.reshape(NI,4,180).mean((0,2))).round(1).tolist(),'written %.1f'%(100*(Y[a][:,:,3]==0).mean()),'program lost (median line) %d'%np.median(F[a]),'tokens %d of at most %d'%(np.mean(np.minimum(k,N)),N))
ci=lambda d:"%+.2f [%.2f, %.2f]"%(d.mean(),*np.percentile(W@d/NI,(2.5,97.5)))
for t,a,b in(('MATRIX','Z9','R1'),('WAITING','R1','Z1'),('both (on file)','Z9','Z1')):
    k=(Y[a][:,:,3]==0)&(Y[b][:,:,3]==0);d=np.array([100*((Y[a][i,k[i],4]>0).mean()-(Y[b][i,k[i],4]>0).mean()) if k[i].any() else 0. for i in range(NI)]);e=np.minimum(F[a],F[b]);z=lambda x:np.array([(Y[x][i,:e[i],0]>0).sum() for i in range(NI)]);x,v=z(a),z(b);q=100*(W@(x-v))/(W@e)
    D=100*((Y[a][:,:,4]>0).mean(1)-(Y[b][:,:,4]>0).mean(1));l,u=np.percentile(W@D/NI,(1.25,98.75));g='PASSES' if D.mean()>=1.9 and l>0 else 'NOT THE LOSS (upper end < 1.9)' if u<1.9 else 'OPEN'
    print(f'{t}: {a} - {b} all lines',ci(D),f'97.5 % [{l:.2f}, {u:.2f}] -> {g}','| both wrote',ci(d),f'| recall slips a 100 {100*(x-v).sum()/e.sum():+.2f} [%.2f, %.2f]'%tuple(np.percentile(q,(2.5,97.5))),'| largest single text %.2f of the mean'%(D[np.abs(D).argmax()]/NI))
