"""read388.py CAP A B [C ..] (host): counters, arm A against B, C ..: all lines, lines both really wrote, recall slips before the first program failure of either; 95 %; from read372.py"""
import json,sys,numpy as np,tokenizers,mk318c as S,grade269 as G
c,*A=sys.argv[1:];T=tokenizers.Tokenizer.from_file(G.D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');NI,n=100,720;I=[S.gen(i) for i in range(NI)];W=np.random.default_rng(0).multinomial(NI,[1/NI]*NI,20000);Y,F={},{}
for a in A:
    o={int(r['rid'].split('_')[1]):r for r in map(json.loads,open(G.D+f'E-0194/b/q179kr{c}{a}.jsonl'))};assert len(o)==NI,a
    Y[a]=np.stack([G.one(*I[i],T.decode(o[i]['gen'])) for i in range(NI)]);F[a]=np.array([min(np.flatnonzero((Y[a][i,:,3]>0)|(Y[a][i,:,1]>0)),default=n) for i in range(NI)]);r=Y[a][:,:,4]>0
    print(a,'right of 720 %.1f'%(100*r.mean()),'by quarter of lines',(100*r.reshape(NI,4,180).mean((0,2))).round(1).tolist(),'written %.1f'%(100*(Y[a][:,:,3]==0).mean()),'program lost (median line) %d'%np.median(F[a]),'tokens %d'%np.mean([len(o[i]['gen']) for i in range(NI)]))
ci=lambda d:'%+.2f [%.2f, %.2f]'%(d.mean(),*np.percentile(W@d/NI,(.625,99.375)))
a=A[0]
for b in A[1:]:
    k=(Y[a][:,:,3]==0)&(Y[b][:,:,3]==0);d=np.array([100*((Y[a][i,k[i],4]>0).mean()-(Y[b][i,k[i],4]>0).mean()) if k[i].any() else 0. for i in range(NI)]);e=np.minimum(F[a],F[b]);z=lambda x:np.array([(Y[x][i,:e[i],0]>0).sum() for i in range(NI)]);x,y=z(a),z(b);q=100*(W@(x-y))/(W@e)
    print(f'{a} - {b}: all lines',ci(100*((Y[a][:,:,4]>0).mean(1)-(Y[b][:,:,4]>0).mean(1))),'| both wrote',ci(d),f'| recall slips a 100 lines {100*(x-y).sum()/e.sum():+.2f} [%.2f, %.2f] ({x.sum()} / {y.sum()} of {e.sum()})'%tuple(np.percentile(q,(.625,99.375))))
