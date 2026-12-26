"""read141.py [PREFIX]: step 141, frozen reading (plan.md, step 141 as CHANGED 12-27 02:50). E-0194/b/j141{S,F}_{0,1,2}, j141N_{0,1}.jsonl.r141.npz, prediction E-0194/pred141b.npz. KL = KL(U || arm), U = state 8 bit + queue, KV 3 bit; beside it KL to the exact state. 10,000 bootstrap draws over texts.
Reading value of a text and arm = mean KL over tokens s .. s + 2,047, for the late arm and for its twin from the first token; pooled = mean of both s. The verdict is taken on pooled; each s is told beside.
P1 TURNS ROUND: KL(SL late) / KL(FA late) < 1 and KL(SL from the start) / KL(FA from the start) > 1, both intervals off 1. Else FAILS.
P2: share = KL(late) / KL(from the start), SL and FA, each window, against pred141b's price-weighted 1 - a^(2n): |difference| <= .15 in every window. Beside, not in the verdict: aligned form, NP, damage itself (KL x 1,000)
P3 ROOM: gain = 1 - mean over texts of the lowest of {SL, FA, NP, KV, KC} / mean of the best single arm. NO ONLINE CHOICE NEEDED if the interval's upper end < 5 %. The lowest of a text is taken on noise too, so the gain is an upper bound; split halves (alternating stretches of 128 tokens: chosen on one, read on the other) beside
P4: NP - the better of KV (oldest blocks) and KC (as many after a prefix of 14 blocks; no twin from the first token) over 0 to 2,048 tokens, paired; the better one is taken anew in every draw: NP CHEAPER / KV CHEAPER if the interval is off 0, else OPEN; both are printed"""
import sys,os,glob,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/';pre=sys.argv[1] if len(sys.argv)>1 else 'j141';W=((0,64),(64,256),(256,1024),(1024,2048));Z={};B={}
for g,n in(('S','SL'),('F','FA'),('N','NP')):
    F=[np.load(f) for f in sorted(glob.glob(os.environ.get('R141_DIR',D+'b/')+f'{pre}{g}_[0-2].jsonl.r141.npz'))];assert len(F)==(2 if g=='N' else 3) or len(sys.argv)>1,('not complete',g,len(F));ar=F[0]['arms'].tolist();S=F[0]['s'].tolist();t=sum((z['rids'].tolist() for z in F),[]);o=np.argsort(t);tx=[t[i] for i in o]
    for r in('kl_u','kl_e'):
        x=np.concatenate([z[r] for z in F]).astype(float)[o]
        for i,a in enumerate(ar): Z[r,a if a in 'EU' else {'S':n,'K':'KV','C':'KC'}[a[0]]+a[1:],g]=x[:,i]
    B[n]=float(np.median(np.concatenate([z['err'] for z in F])[:,:,F[0]['bits'][:,1]==3]))
    if g=='S': T0=tx;print('texts',len(tx),'s',S,'; bytes freed: state',int(F[0]['stfree']),'KV',int(F[0]['kvfree']),'m',int(F[0]['m']))
    assert tx==T0
n=len(T0);ix=np.random.default_rng(141).integers(0,n,(10000,n));O=dict(SL='S',FA='F',NP='N',KV='S',KC='F');A=list(O);print('conversion error at 3 bit, median',B)
u=[Z['kl_e','U',g] for g in 'SFN'];m=np.isfinite(u[0]);print('KL(E || U) x 1,000 in the three batches',[round(1000*float(np.nanmean(x)),4) for x in u],'; largest difference between batches',max(float(np.abs(x[m]-u[0][m]).max()) for x in u[1:]),'(U is the same run in each if 0)')
def win(r,a,s,late,w): return Z[r,a+(str(s) if late else '0'),O[a]][:,s+w[0]:s+w[1]].mean(1)
ci=lambda f:np.percentile(f(ix),(2.5,97.5),axis=0);ra=lambda x,y:(lambda f:(f(np.arange(n)[None])[0],*ci(f)))(lambda i:x[i].mean(1)/y[i].mean(1));df=lambda x:(x.mean(),*np.percentile(x[ix].mean(1),(2.5,97.5)));p=lambda v,k=3:f'{v[0]:.{k}f} [{v[1]:.{k}f}, {v[2]:.{k}f}]';P=np.load(D+'pred141b.npz')
sel=[('pooled',S)]+[(f's {s}',[s]) for s in S];V={}
for r,nm in(('kl_u','reference U (8 bit): THE READING'),('kl_e','reference E (exact state), beside')):
    q=lambda a,late,w,ss:np.mean([win(r,a,s,late,w) for s in ss],0);print('\n=====',nm)
    for t,ss in sel:
        print(f'--- {t}: KL x 1,000 in {W} and 0-2,048')
        for a in A:
            for l in((1,0) if a!='KC' else (1,)): print(f'  {a} {"late      " if l else "from start"} '+'  '.join(f'{1000*q(a,l,w,ss).mean():8.3f}' for w in(*W,(0,2048))))
        L={a:q(a,1,(0,2048),ss) for a in A};X={a:q(a,0,(0,2048),ss) for a in('SL','FA')};x,y=ra(L['SL'],L['FA']),ra(X['SL'],X['FA']);v='TURNS ROUND' if x[2]<1<y[1] else 'FAILS';print(f'P1 {v}: SL / FA late {p(x)}, from the start {p(y)}');V[r,t,1]=v
        k=[];z={}
        for a in('SL','FA','NP'):
            sh=[ra(q(a,1,w,ss),q(a,0,w,ss)) for w in W];pr=P[{'SL':'slow_price_independent','FA':'fast_price_independent','NP':'np_price'}[a]];al=P[{'SL':'slow_price_aligned','FA':'fast_price_aligned'}[a]] if a!='NP' else None;d=[h[0]-c for h,c in zip(sh,pr)]
            if a!='NP': k+=d
            print(f'P2 {a} share '+'  '.join(map(p,sh)));print('     predicted '+'  '.join(f'{c:.3f}' for c in pr)+' | difference '+'  '.join(f'{c:+.3f}' for c in d)+' | within .15 '+' '.join('yes' if abs(c)<=.15 else 'no' for c in d)+('' if al is None else ' | aligned '+'  '.join(f'{c:.3f}' for c in al))+' | damage predicted x 1,000 '+'  '.join(f'{1000*c:.2f}' for c in P['dam_'+a]))
        v='HOLDS' if max(map(abs,k))<=.15 else 'FAILS';print('P2',v,f'(largest miss of SL, FA {max(map(abs,k)):.3f})');V[r,t,2]=v
        M=np.stack([L[a] for a in A],1);g=lambda i:1-M[i].min(2).mean(1)/M[i].mean(1).min(1);G=(float(g(np.arange(n)[None])[0]),*ci(g));H=np.stack([np.stack([np.mean([Z[r,a+str(s),O[a]][:,s:s+2048].reshape(n,16,128).mean(2)[:,h::2].mean(1) for s in ss],0) for a in A],1) for h in(0,1)],1)
        def sp(i):
            o=0
            for h in(0,1): c,e=H[i][:,:,h],H[i][:,:,1-h];b=c.mean(1).argmin(1);o=o+1-np.take_along_axis(e,c.argmin(2)[...,None],2)[...,0].mean(1)/np.take_along_axis(e.mean(1),b[:,None],1)[:,0]
            return o/2
        Sp=(float(sp(np.arange(n)[None])[0]),*ci(sp));v='NO ONLINE CHOICE NEEDED' if G[2]<.05 else 'ROOM' if G[1]>=.05 else 'OPEN';print(f'P3 {v}: best single {A[int(M.mean(0).argmin())]}, gain of the best a text {p(G)}; by split halves {p(Sp)}; winners a text',{a:int((M.argmin(1)==i).sum()) for i,a in enumerate(A)});V[r,t,3]=v
        bB=2621440/2539520;bk=lambda i:1000*(L['NP'][i].mean(1)-bB*np.minimum(L['KV'][i].mean(1),L['KC'][i].mean(1)))      # per byte: KV damage scaled to the bytes the state action frees (review 1227-0345 B1)
        rw=lambda i:1000*(L['NP'][i].mean(1)-np.minimum(L['KV'][i].mean(1),L['KC'][i].mean(1)));print('   raw, bytes unequal (diagnostic):',p((float(rw(np.arange(n)[None])[0]),*ci(rw))));e=(float(bk(np.arange(n)[None])[0]),*ci(bk));v='NP CHEAPER' if e[2]<0 else 'KV CHEAPER' if e[1]>0 else 'OPEN';print(f'P4 {v}: NP - better of KV, KC ({"KV" if L["KV"].mean()<L["KC"].mean() else "KC"}), KL x 1,000: {p(e)}');[print(f'   NP - {b}: {p(df(1000*(L["NP"]-L[b])))}; ratio {p(ra(L["NP"],L[b]))}; NP lower in {(L["NP"]<L[b]).sum()} of {n} texts; by window '+'  '.join(p(df(1000*(q('NP',1,w,ss)-q(b,1,w,ss)))) for w in W)) for b in('KV','KC')];V[r,t,4]=v
print('\nVERDICT (reference U, pooled over s):',' | '.join(f'P{i} {V["kl_u","pooled",i]}' for i in(1,2,3,4)),'; the same with reference E:',' | '.join(f'P{i} {V["kl_e","pooled",i]}' for i in(1,2,3,4)))
