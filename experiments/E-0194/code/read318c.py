"""read318c.py (host): step 318, COUNTERS, 100 new texts (seed 318), .50, 720 lines, one sample. Written 12-31 01:1x, before any output was read. U = ucd318 (uncompressed, vLLM), G, Q, L = q179kd1?. L must hold G's text to G's end (checked)
FROZEN (plan.md, mk318l.py): an arm keeps the format if arm - G >= +1.5 right lines (% of 720), interval above 0, AND its ADDED lines (past G's last line in the same text, up to the arm's own last line) are right at >= .50 of U's rate on the same lines; both upper ends < +1.5: retired for content. TIMING Q - L lower end > 0: the joint search is credited, else L
Told beside, no word: right on the lines BOTH wrote (common reach), fresh errors, form breaks, U ends >= 90 % (reference usable)
Last line = last line of the program the arm wrote readably. Bootstrap by text, 4,000"""
import json,numpy as np,tokenizers,mk318c as S,grade269 as G,brk304 as B
T=tokenizers.Tokenizer.from_file(G.D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');NI=100;n=720;I=[S.gen(i) for i in range(NI)];W=np.random.default_rng(0).multinomial(NI,[1/NI]*NI,4000);A={};raw={}
q=lambda d:np.percentile(W@d/NI,[2.5,97.5]);ci=lambda d:f'{d.mean():+.2f} [{q(d)[0]:.2f}, {q(d)[1]:.2f}]'
for a in 'UGQL':
    o={}
    for l in open(G.D+'E-0194/b/'+('ucd318.jsonl' if a=='U' else f'q179kd1{a}.jsonl')): r=json.loads(l);i=int(r['rid'].split('_')[1]);assert i not in o;o[i]=r
    assert len(o)==NI,(a,len(o));raw[a]=o;Y=np.stack([G.one(*I[i],T.decode(o[i]['gen'])) for i in range(NI)]);assert Y.shape[1]==n;E=np.array([max(np.flatnonzero(Y[i,:,3]==0),default=-1)+1 for i in range(NI)]);A[a]=Y,E
    print(a,'right %.1f'%(100*(Y[:,:,4]>0).mean()),'quarters',[round(100*(Y[:,s:s+180,4]>0).mean(),1) for s in range(0,n,180)],'ends %d %%'%(100*np.mean([bool(o[i].get('stopped')) for i in range(NI)])),'tokens %d last line %d'%(np.mean([len(o[i]['gen']) for i in range(NI)]),E.mean()),'form breaks',B.breaks('ucd318' if a=='U' else 'q179kd1'+a))
for i in range(NI): g=raw['G'][i]['gen'];assert raw['L'][i]['gen'][:len(g)]==g,('L is not G\'s text',i)
r=lambda a:100*(A[a][0][:,:,4]>0).mean(1);keep={}
def common(a,b,f): e=np.minimum(A[a][1],A[b][1]);h=lambda x,i:100*f(A[x][0][i,:e[i]]).mean() if e[i] else 0.;return np.array([h(a,i)-h(b,i) for i in range(NI)])
right=lambda Y:Y[...,4]>0;fresh=lambda Y:(Y[...,:4]>0).any(-1)
for a in 'QL':
    d=r(a)-r('G');x=u=m=0
    for i in range(NI): s,e=A['G'][1][i],A[a][1][i];x+=(A[a][0][i,s:e,4]>0).sum() if e>s else 0;u+=(A['U'][0][i,s:e,4]>0).sum() if e>s else 0;m+=max(e-s,0)
    ok=d.mean()>=1.5 and q(d)[0]>0;c=u>0 and x>=.5*u;keep[a]=ok and c;print(f'{a} - G all lines {ci(d)} | added lines {m}: right {100*x/max(m,1):.1f} %, uncompressed on the same lines {100*u/max(m,1):.1f} % (ratio {x/max(u,1):.2f}) | bar 1 {ok}, bar 2 {c} | common reach right {ci(common(a,"G",right))} fresh errors {ci(common(a,"G",fresh))}')
print('FORMAT','KEPT by '+' and '.join(a for a in keep if keep[a]) if any(keep.values()) else 'RETIRED for content' if all(q(r(a)-r('G'))[1]<1.5 for a in 'QL') else 'BARS NOT MET, not retired')
d=r('Q')-r('L');print('Q - L',ci(d),'common reach',ci(common('Q','L',right)),'| TIMING','joint search credited' if q(d)[0]>0 else 'not credited: L');print('U - G',ci(r('U')-r('G')),'common reach',ci(common('U','G',right)))
