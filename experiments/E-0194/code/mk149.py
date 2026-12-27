"""mk149.py (host or container; const and law: container CPU): step 149, arms JKA (kind HjK) and KA (kind HKs) of joint149.py on the items, seeds, order and limits of step 144; formulas, checks and paths of mk144.py (imported, not edited). Class a = N4, b = N8
  const     U8a_cmp.npz (E-0191/out/coef), made as mk142.py const made U8h, target = the law of A2 + its constants (A2F's law after </think>). A2 + A2_cmp was never measured itself: A2_cmp is per head the constant of the uniform map of its width, so the target is composed per head from the measured laws of U2u .. U8u (16 texts, E-0194/law), as RES78 was
              ah = (a* - a8) / (1 + b8),  1 + bh = (1 + b*) / (1 + b8),  1 + ch = (1 + c*) / (1 + c8); a* > 0 -> 0; b*, c* shrunk by the jackknife; kap 127; ph = slope of one encode by A2's codec over U8's (dev149/p_0.npy)
            the extra loss x (RES78 A2F) is NOT in the constants: joint149.py applies the same x in both stages, so while thinking 1 + a = (1 + a*)(1 + x) in both and after </think> 1 + a*
  go a|b    bd44cJK_KK -> bd49cJA_KK, bd49cKA_KK, every ledger walked first      smoke   s149 (JKA, KA), s149z (joint149.py) and s149k (joint144.py): JK's own plan and constants, no loss, the same rows      ledger   the driver's Row against the formulas
  lawspec   s149l{f,n,g,m}: law149.py on the 16 texts of s142l*: A2 with / without the loss, U8 + U8a with / without; U8u = s142lu on file
  check SPEC..   ledger, blocks and conversion against the formula at every token; the loss against the row's own tokens (on before, off from its first </think>, writes in each stage by formula); bd49 parts also against JK / K as they ran, where on file
  same      s149z against s149k bit for bit, and what s149 did at </think>      law   LAW and GAIN by step 142's measure and limits, while thinking and after </think>
  bytes     A2's state is 6,998,368 B, 512 more than HX1017: the real bytes are charged (never over the limit)
  end | end1 | grade | grade1  bJA bKA (aJA aKA)   as mk144.py -> e35_d49ARM(1), results/pu_d49ARM(1)_*. Prints no score"""
import json,os,sys,glob,inspect
import mk144 as Z
M,K,R,E,Y=Z.M,Z.K,Z.R,Z.E,Z.Y;PB,UB,WIN,blk,rd,kd,sx,b8,b4,b2,s0=Z.PB,Z.UB,Z.WIN,Z.blk,Z.rd,Z.kd,Z.sx,Z.b8,Z.b4,Z.b2,Z.simJ;TE=K.K7.TE;A_=E[:-len('E-0194/b/')];CO=A_+'E-0191/out/coef/';PBH,PB=PB,6998368;KIND=dict(JA=('HjK','JK'),KA=('HKs','K'));NCONV=3
def setpb(v): Z.PB=Y.PB=v
def simJ(k,p,end,m,pb=PB):
    """mk144.simJ with the bytes pb charged for the end plan"""
    setpb(pb)
    try: return s0(k,p,end,m)
    finally: setpb(PBH)
head=lambda *_:dict(plan='U8',cmp='U8a',ub=UB,plan2='A2',cmp2='A2',pb=PB,mode='gen',kv2='signed',cvt='slope')
def const():
    import numpy as np,torch,mk142 as Q
    p=torch.load(A_+'E-0194/A2.pt',weights_only=False,map_location='cpu')['plan'];w=np.stack([np.asarray(p[k][0]) for k in sorted(p)]).astype(int);assert int(sum(b*2048+256+(1024 if b==2 else 256) for b in w.ravel())+8*264*768+96)==PB
    a2=np.load(CO+'A2_cmp.npz');U={q:np.load(CO+f'U{q}u_cmp.npz') for q in(2,3,4,6,8)};assert str(a2['plan'])=='A2' and all((a2[x]==sum(np.where(w==q,U[q][x],0) for q in U).astype(np.float32)).all() for x in('ah','bh','ch')),'A2_cmp is not the composed one'
    G=sum(np.where((w==q)[None,...,None,None],Q.gram(Q.LAW+f'U{q}u'),0) for q in U);raw,o=Q.fit(G);u,o8=Q.fit(Q.gram(Q.LAW+'U8'));uu=Q.fit(Q.gram(Q.LAW+'U8u'))[0];t=Q.shrunk(G);t[...,0]=np.minimum(raw[...,0],0);off=~o|~o8|(u[...,:2]<-.5).any(-1);g=1+u[...,1]
    h=np.stack([(t[...,0]-u[...,0])/g,(1+t[...,1])/g-1,(1+t[...,2])/(1+u[...,2])-1],-1);h[off]=0;P=np.stack([u[...,0]+g*h[...,0],g*(1+h[...,1])-1,(1+u[...,2])*(1+h[...,2])-1],-1)
    q=np.load(A_+'E-0194/dev149/p_0.npy');m=q.reshape(-1,3,24,32).mean(0);z=np.load(CO+'U8h_cmp.npz')['ph'];hx=np.minimum(m[2]/np.maximum(m[1],1e-6),1);print(f'prompt slopes from {len(q)} states; HX1017 by the same script against U8h ph: largest difference {np.abs(hx-z).max():.4f}, mean {np.abs(hx-z).mean():.5f}');ph=np.minimum(m[0]/np.maximum(m[1],1e-6),1);assert np.isfinite(h).all() and np.isfinite(ph).all() and h.shape==(24,32,3) and .3<ph.min()
    assert not os.path.exists(CO+'U8a_cmp.npz'),'U8a_cmp.npz is there already: not overwritten';np.savez(CO+'U8a_cmp.npz',ah=h[...,0],bh=h[...,1],ch=h[...,2],kap=127.,tau=.05,plan='U8',ph=ph,target=t,raw=raw,law8=u);x=np.load(CO+'RES78.npz')['A2F']
    print('written U8a_cmp.npz; not reachable, constants 0:',[(int(a),int(b),int(w[a,b]),'A2 %.3f U8 %.3f'%(raw[a,b,0],u[a,b,0])) for a,b in np.argwhere(off)],'; a* > 0 set to 0:',int((raw[...,0]>0).sum()),'sum %.3f max %.4f'%(raw[...,0].clip(0).sum(),raw[...,0].max()));print('ah min %.3f; bh %.3f to %.3f; ch %.3f to %.3f; ph %.3f to %.3f, sum of 1 - ph %.1f (HX1017 %.1f)'%(h[...,0].min(),h[...,1].min(),h[...,1].max(),h[...,2].min(),h[...,2].max(),ph.min(),ph.max(),(1-ph).sum(),(1-z).sum()))
    for s,c in(('after </think>',lambda a:a),('while thinking',lambda a:(1+a)*(1+x)-1)): d,e=np.abs(c(P[...,0])-c(raw[...,0])).sum(),np.abs(uu[...,0]-c(raw[...,0])).sum();print(f'{s}: summed |predicted a of U8a - A2F| {d:.3f}, |U8u - A2F| {e:.3f}, ratio {d/e:.3f}; sum of a, A2F {c(raw[...,0]).sum():.2f}')
def go(c):
    for a,(k,src) in KIND.items():
        g=dict(state=[],three=[],two=[]);N=[];lo=al=0
        for f in sorted(glob.glob(R+f'bd44{c}JK_[0-9][0-9].json')):
            d=json.load(open(f));O=[];q=rd(os.path.basename(f)[:-5].replace(f'bd44{c}JK',f'bd40{c}K'))['rows'];w=lambda X:[(x['group'],x['seed'],x['prompt_ids'],x['meta']['M'],x['n_end'],x['rid'][-1]) for x in X];assert w(q)==w(d['rows']),'K and JK have other rows'
            for x in d['rows']:
                p=len(x['prompt_ids']);m=x['meta'];assert kd(x)=='HjK' and not x['hist'] and x['rid'][:-1]==f"{x['group']}_44{c}JK" and x['sched']==[[1,['rsr']]];F=simJ(k,p,p+x['n_end'],m['M']);assert None not in F.values(),(x['rid'],p);s=sx(F) if k!='HKs' else -1;F0=simJ(k,p,p+x['n_end'],m['M'],PBH);lo+=sum(F[n][0]!=F0[n][0] for n in F);al+=len(F);assert s==(sx(F0) if k!='HKs' else -1) and all(F[n][0]==F0[n][0] or F0[n][1]+PB-PBH>m['M'] for n in F);g['state'].append(s-p if s>0 else 0)
                for n,i in(('three',1),('two',2)): g[n].append(next((n_-p for n_,v in F.items() if sum(v[0][i:])),0))
                O.append(dict(x,rid=f"{x['group']}_49{c}{a}{x['rid'][-1]}",meta=dict(m,label='step149',plan='A2',arm=f'd49{c}{a}',j=k,res='A2F',gate=1)))
            json.dump(dict(head(),rows=O),open(R+f"bd49{c}{a}_{os.path.basename(f)[-7:-5]}.json",'w'));N.append(len(O))
        assert N;print(f'bd49{c}{a}_00..{len(N)-1:02d} rows',N,f'items, seeds, order, limits of {src}; block widths of {src} at all but {lo} of {al} tokens (there one block goes down earlier, for the {PB-PBH} B A2 has more), conversion at its token; every text fits at every token | written tokens at the conversion of the state',M.rng(g['state']),'| first lowering to 3 bit',M.rng(g['three']),'| to 2 bit',M.rng(g['two']))
def smoke():
    no={tuple(r['prompt_ids']) for r in rd('sp_HX1017')['rows']};G=[]
    for l in open(A_+'E-0190/out/d/EE_0.jsonl'):
        r=json.loads(l);g=r['gen']
        if tuple(r['prompt_ids']) not in no and TE in g and 60<len(r['prompt_ids'])<250 and 650<g.index(TE)<1000 and len(g)>g.index(TE)+230 and TE not in r['prompt_ids']: G.append(r)
    r=min(G,key=lambda r:(r['gen'].index(TE),r['group']));P=r['prompt_ids'];p=len(P);e=r['gen'].index(TE)+1;h=r['gen'][:e+200];s=rd('s140H')['rows'][0];p2=len(s['prompt_ids'])
    c1=UB+WIN+100000;c2=UB+WIN+3*b4+1000;c3=PB+WIN+8*b2+1000;c4=next(m for m in range(UB+WIN+2*b4,UB+WIN+40*b4,b4//4) if p+e+20<sx(simJ('HjK',p,p+len(h)+30,m))<p+e+175);far=1<<40
    def g(i,k,m,src,ids,hist,n): return dict(s,rid=f'{i}_{k}',group=src,prompt_ids=ids,hist=hist,t_b=max(1,len(hist)),after='free',seed=149,n_end=n,meta=dict(s['meta'],arm='s'+k,j=k,M=m,last=len(ids)+n))
    n=len(h)+30;S=[g(0,'HjK',far,r['group'],P,h,n),g(1,'HjK',c1,r['group'],P,h,n),g(2,'HjK',c4,r['group'],P,h,n),g(3,'HKs',c3,r['group'],P,h,n),g(4,'HjK',far,r['group'],P+r['gen'][:e+4],[],150),g(5,'HjK',c2,s['group'],s['prompt_ids'],[],1200)]
    for x in S: q=len(x['prompt_ids']);F=simJ(kd(x),q,q+x['n_end'],x['meta']['M']);assert None not in F.values(),x['rid'];print(x['rid'],'prompt',q,'forced',len(x['hist']),'steps',x['n_end'],'limit',x['meta']['M'],'</think> is token',e if x['hist'] else '-','; state converted after',sx(F)-q if kd(x)=='HjK' and sx(F)>0 else 'never','tokens; at the end',F[q+x['n_end']][:2])
    assert sum(sx(simJ('HjK',len(x['prompt_ids']),len(x['prompt_ids'])+x['n_end'],x['meta']['M']))>0 for x in S if kd(x)=='HjK')==NCONV
    jk=dict(plan='U8',cmp='U8h',ub=UB,plan2='HX1017',cmp2='HX1017_u2',pb=PBH,mode='gen',kv2='signed',cvt='slope');w=lambda n,H,X:json.dump(dict(H,rows=X),open(R+n+'.json','w'))
    w('s149',head(),[dict(x,meta=dict(x['meta'],res='A2F',gate=1)) for x in S]);w('s149z',jk,[dict(x,meta=dict(x['meta'],res='NONE',gate=1)) for x in S]);w('s149k',jk,S)
def lawspec():
    for n,(p,c,x) in dict(f=('A2','A2','A2F'),n=('A2','A2','NONE'),g=('U8','U8a','A2F'),m=('U8','U8a','NONE')).items(): d=rd('s142lh');X=[dict(r,meta=dict(r['meta'],res=x,gate=0)) for r in d['rows']];assert len(X)==48;json.dump(dict(plan=p,cmp=c,rows=X),open(R+f's149l{n}.json','w'));print('s149l'+n,p,c,x,len(X),'rows')
def ledger():
    import joint149 as J;s=J.text()[0];s0=open(os.path.join(os.path.dirname(J.text()[1]),'joint144.py')).read();q=lambda s:s[s.index("HB=lambda j,w:"):s.index("# ------",s.index("HB=lambda j,w:"))];assert q(s)==q(s0);print('Row and byte table of joint149.py = the text of joint144.py; with HX1017 and with A2 bytes:');Z.ledger();setpb(PB);Z.ledger();setpb(PBH)
def runs(st,c,a):
    import numpy as np;H={}
    for f in sorted(glob.glob(E+f'd{st}{c}{a}_[0-9][0-9].jsonl.j107.npz')): z=dict(np.load(f).items());H.update({g.replace(f'_{st}{c}{a}','_'):(z,i) for i,g in enumerate(z['rids'].tolist())})
    return H
def check(q,d):
    """ledger as mk144.check; the loss of every row against its own tokens; against JK / K as they ran"""
    import numpy as np;setpb(d['pb'])
    try: t=Z_check(q,d)
    finally: setpb(PBH)
    n=NAME[0];x0=d['rows'][0]['meta']
    if 'res' in x0:
        l=dict(np.load(E+n+'.jsonl.loss.npz').items());G={r['rid']:r for r in K.K7.slim(E+n+'.jsonl')};c=o=0;assert (l['want']==l['acc']).all()
        for r,x in enumerate(d['rows']):
            g=list(G[x['rid']]['gen']);assert x['rid']==l['rids'][r] and l['res'][r]==x['meta']['res'];p=len(x['prompt_ids']);y=g.index(TE)+1 if TE in g[:-1] else -1;s=int(q['state'][r]);on=(y if y>0 else len(g))-1;a=0 if kd(x)=='HKs' else on if s<0 else min(on,s-p);assert int(l['off'][r])==y and l['want'][:,r].tolist()==[a,on-a],(x['rid'],'extra loss: off at',int(l['off'][r]),'own </think>',y,'writes',l['want'][:,r].tolist(),[a,on-a]);c+=y>0;o+=on
        print(f"   {'extra loss (factor 1: none)' if x0['res']=='NONE' else 'extra loss'} on in all {o} writes before the row's own </think>, off from the write of </think> on in {c} of {len(d['rows'])} rows (others never closed), split between the stages by the token of the conversion")
    if x0['arm'][:3]=='d49' and not d['rows'][0]['hist']:
        c,a=x0['arm'][3],x0['arm'][4:];H=runs(*(('44',c,'JK') if a=='JA' else ('40',c,'K')));m=u=o=0
        for r,x in enumerate(d['rows']):
            g=f"{x['group']}_{x['rid'][-1]}"
            if g not in H: continue
            z,i=H[g];p=len(x['prompt_ids']);la=min(int(q['last'][r]),int(z['last'][i]));k=slice(p+1,la+1);F=simJ(kd(x),p,la,x['meta']['M'],PBH);assert z['M'][i]==x['meta']['M'] and z['plen'][i]==p and all(z['pw'][i,n].tolist()[:3]==v[0] and z['ledger'][i,n]==v[1] for n,v in F.items()),(x['rid'],KIND[a][1],'as run is not the formula');w=(q['pw'][r,k]!=z['pw'][i,k]).any(1);S0=z['ledger'][i,k].astype(np.int64);assert (S0[w]+PB-PBH>x['meta']['M']).all() and (q['ledger'][r,k][~w]-S0[~w]<=PB-PBH).all() and (q['ledger'][r,k][~w]>=S0[~w]).all(),(x['rid'],'against',KIND[a][1],'as run');o+=int(w.sum())
            if a=='JA': S,T=int(q['state'][r]),int(z['state'][i]);assert S==T or min(S,T)<0,(x['rid'],'conversion',S,T)
            m+=1;u+=k.stop-k.start
        print(f"   against {KIND[a][1]} as it ran: {m} of {len(d['rows'])} rows on file, widths equal at {u-o} of {u} common tokens, one block one bit lower at the other {o} (where {PB-PBH} B more did not fit), bytes + {PB-PBH} in the end plan"+(', conversion at the same token' if a=='JA' else ''))
    return t
Z_check=Z.check;NAME=['']
def gcheck(q,d):
    """from grade140.py, which gives no name: found by the row ids"""
    a=d['rows'][0]['meta']['arm'];NAME[0]=next(os.path.basename(f)[1:-5] for f in sorted(glob.glob(R+f'b{a}_[0-9][0-9].json')) if [x['rid'] for x in json.load(open(f))['rows']]==[x['rid'] for x in d['rows']]);return check(q,d)
M.check=gcheck
def checkq(q,d):
    """for cpu149.py: the stub emits the forced tokens, then 0"""
    import numpy as np;setpb(d['pb'])
    try: t=Z_check(q,d)
    finally: setpb(PBH)
    l=dict(np.load(sys.argv[sys.argv.index('--out')+1]+'.loss.npz').items());assert (l['want']==l['acc']).all()
    for r,x in enumerate(d['rows']): h=x['hist'];p=len(x['prompt_ids']);y=h.index(TE)+1 if TE in h else -1;on=(y if y>0 else x['n_end'])-1;s=int(q['state'][r]);a=0 if kd(x)=='HKs' else on if s<0 else min(on,s-p);assert int(l['off'][r])==y and l['want'][:,r].tolist()==[a,on-a],(x['rid'],int(l['off'][r]),y,l['want'][:,r].tolist(),[a,on-a])
    print('[cpu] extra loss off at',l['off'].tolist(),'writes under it by stage',l['want'].tolist(),'= formula; samples',len(l['smp']));return t
def same():
    import numpy as np;G={};bad=0;X={n:rd(n)['rows'] for n in('s149','s149z','s149k')};Q={n:dict(np.load(E+n+'.jsonl.j107.npz').items()) for n in X}
    for n in X:
        for l in open(E+n+'.jsonl'): r=json.loads(l);G[n,int(r['rid'][0])]=(list(r['gen']),r['st'])
    def say(w,ok):
        nonlocal bad
        bad+=not ok;print(w,'PASS' if ok else 'FAIL')
    for i,x in enumerate(X['s149']): a,b=G['s149z',i],G['s149k',i];say(f"(i) {x['rid']}: joint149.py with JK's plan and constants, no loss = joint144.py: {len(a[0])} / {len(b[0])} tokens ({len(x['hist'])} forced), {len(a[1])} step records:",a==b and len(a[1])==len(a[0])-1>=8)
    say('(i) ledger, widths, conversions and prompt slopes of the two equal:',all((Q['s149z'][k]==Q['s149k'][k]).all() for k in('ledger','pw','n2','state','last')) and (np.load(E+'s149z.jsonl.ph.npz')['s']==np.load(E+'s149k.jsonl.ph.npz')['s']).all())
    l=np.load(E+'s149.jsonl.loss.npz');s=l['smp'];xm=np.load(CO+'RES78.npz')['A2F'][23].min()
    for r in(0,1,2,3):
        y=int(l['off'][r]);v=s[s[:,0]==r];b,a=v[v[:,1]<y],v[v[:,1]>=y];cv=int(Q['s149']['state'][r])-len(X['s149'][r]['prompt_ids']);say(f"(ii) {X['s149'][r]['rid']}: </think> is token {y}, state "+(f'converted after {cv}' if cv>0 and kd(X['s149'][r])=='HjK' else 'in one stage')+f"; matrix read / matrix stored, layer 23, strongest head: {b[:,5].min():.4f} to {b[:,5].max():.4f} in {len(b)} samples before (1 + x = {1+xm:.4f}), {a[:,5].min():.4f} to {a[:,5].max():.4f} in {len(a)} from it on (first at token {int(a[:,1].min())}):",y==X['s149'][r]['hist'].index(TE)+1 and len(b)>50 and len(a)>20 and np.abs(b[:,5]-1-xm).max()<2e-3 and (a[:,5]==1).all() and (b[:,3]==1).all() and (a[:,3]==0).all() and int(a[:,1].min())==y)
    v=s[s[:,0]==4];g=G['s149',4][0];own=TE in g[:-1];say(f"(ii) row 4, </think> inside the PROMPT: loss on from the first token in all {len(v)} samples, own </think> {own}:",TE in X['s149'][4]['prompt_ids'] and (v[0,3]==1) and (own or (v[:,3]==1).all()))
    say('first and second stage both had writes with and without the loss after / before </think>:',all(((s[:,2]==k)&(s[:,3]==o)).any() for k in(0,1) for o in(0,1)));sys.exit(bool(bad))
def law():
    import numpy as np,mk142 as Q;f=lambda n:Q.fit(Q.gram(E+n))[0];L={k:f('s149l'+k) for k in'fngm'};u=f('s142lu');x=np.load(CO+'RES78.npz')['A2F'];bad=0
    for w,a,b in(('while thinking (extra loss on)','g','f'),('after </think> (off)','m','n')):
        d,e=L[a]-L[b],u-L[b];r=np.abs(d[...,0]).sum()/np.abs(e[...,0]).sum();ok=r<.25;j=tuple(map(int,np.unravel_index(np.abs(d[...,0]).argmax(),(24,32))));g=[(np.median(np.abs(d[...,i])),d[...,i].mean()) for i in(1,2)];gk=all(v<.01 and abs(y)<.01 for v,y in g);bad+=(not ok)+(not gk)
        print(f'{w}: summed |a - A2F\'s a|: 8-bit stage {np.abs(d[...,0]).sum():.3f}, U8u {np.abs(e[...,0]).sum():.3f}; sum of a {L[a][...,0].sum():.2f} / {L[b][...,0].sum():.2f}; r {np.corrcoef(L[a][...,0].ravel(),L[b][...,0].ravel())[0,1]:.3f}; largest {np.abs(d[...,0]).max():.4f} at {j}; ratio {r:.3f}, limit .25 LAW','PASS' if ok else 'FAIL','| b, c: median |difference|, mean difference',np.round(g,5).tolist(),'limit .01 each GAIN','PASS' if gk else 'FAIL')
    for k,o,n in(('f','n','A2'),('g','m','8-bit stage')): c=(1+L[o][...,0])*(1+x)-1;print(f'{n}: a with the loss against (1 + a without)(1 + x) - 1: summed difference {np.abs(L[k][...,0]-c).sum():.3f} of {np.abs(x).sum():.2f}')
    t=np.load(CO+'U8a_cmp.npz')['raw'];os.path.exists(Q.LAW+'U8u.jsonl.gain.npz') and print(f"A2's law measured now against the composed target: summed |a| difference {np.abs(L['n'][...,0]-t[...,0]).sum():.3f} (U8u, the two text sets: {np.abs(u-Q.fit(Q.gram(Q.LAW+'U8u'))[0])[...,0].sum():.3f})");print('S149 LAW','PASS' if not bad else 'FAIL');sys.exit(bool(bad))
def old(f):
    s=inspect.getsource(getattr(Z,f)).replace('d44','d49').replace('mk144.py','mk149.py').replace('run144.sh','run149.sh');assert s.count('d49')>=2;ns=dict(vars(Z));ns['head']=head;exec(s,ns);return ns[f]
if __name__=='__main__':
    w,*v=sys.argv[1:]
    if w=='check':
        import numpy as np;bad=0
        for n in v:
            NAME[0]=n[1:] if n[0]=='b' else n
            try: k=check(dict(np.load(E+NAME[0]+'.jsonl.j107.npz').items()),rd(n));print(n,f'bytes, widths and the conversion of the state equal the formula at every token ({k}), never over the limit PASS')
            except AssertionError as e: print(n,'FAIL',e);bad=1
        sys.exit(bad)
    assert w not in('end','end1','grade','grade1') or v[0] in('aJA','aKA','bJA','bKA'),v
    dict(const=const,go=go,smoke=smoke,lawspec=lawspec,ledger=ledger,same=same,law=law,end=lambda a:old('end')(a),end1=lambda a:old('end')(a,True),grade=lambda a:old('grade')(a),grade1=lambda a:old('grade')(a,True))[w](*v)
