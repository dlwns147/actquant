"""mk153.py (host or container; const needs torch: container CPU): step 153 (arm KAr = KA with constants A2r while thinking) and step 150 (arm KD), drivers joint153.py; panel N8, ledger and checks of mk149.py (imported, not edited). Tags Kr, KD
  const [A2r]   A2r_cmp.npz (E-0191/out/coef). Law of the codec with the extra loss on (s149lf = A2 + A2_cmp, s149lg = the 8-bit stage U8 + U8a), FIT on texts 0-7, texts 8-15 only predicted:
                  the loss scales the stored matrix to Y = (1 + x) M0 before the write, so T and the compensation are formed from Y and the constants act on the codec's input, not on M0; the codec's pass of a change is then NOT the
                  1 / (1 + bh) that bh was fitted with without the loss (A2 passes about 1.12). Only the ratio of gains is needed, both measured with the loss on:   log(1 + bh') = log(1 + bh) - s [log(1 + b_A2) - log(1 + b_8)] / e
                  (c, ch alike; e = the codec's log response to the constant, from the uniform maps U{w} -> U{w}u, 16 other texts; s = jackknife shrink over the fit texts as mk142.py). ah stays A2's (0): a already is A2F's.
                  Only the heads with extra loss (x < 0) are refitted; left at A2's: bh or ch of A2 at a bound (-.5, 3), jackknife se of the log gain difference > .05, a fit that is singular. Elsewhere A2's constants
                Also DB7x.npz (step 150): bytes of DB7's state by the ledger's formula, and x = mean over recorded tokens of exp(gc) - 1 per head (one more application of each head's own decay) = predicted size of the doubled decay
  const2 [A2r A2r2]   "refit once more": secant per head from (A2's constants, s149lf) and (A2r, s153lA2r) on the fit texts -> A2r2
  lawspec [A2r]       s153lA2r (law149.py: A2 + A2r, extra loss on, the 48 rows of s149lf), s153ld / s153lb (law153.py: DB7 + DB7_u2, decay doubled / not; rows of s149ln)
  law [A2r]           verdict of step 153 on texts 8-15, and the report on KD's codec
  go                  bd53bKr_NN, bd53bKD_NN from bd49bKA_NN (items, seeds, order, limits = arm K's); every ledger walked first
  smoke               s153 (KAr), s153z (same rows, joint153, cmp2r = A2: exactness), s153k (same rows, joint149 = KA), s153d (KD), 6 rows; s153c / s153cd: short rows for the CPU glue test only
  ledger | check SPEC.. | same | end ARM | end1 | grade ARM | grade1      ARM = bKr | bKD (as mk149.py; prints no score)"""
import os,sys,json,glob,inspect,numpy as np
import mk149 as MK
import mk142 as Q
Z,M,K,R,E,Y=MK.Z,MK.M,MK.K,MK.R,MK.E,MK.Y;PBH,UB,WIN,TE,A_,CO=MK.PBH,MK.UB,MK.WIN,MK.TE,MK.A_,MK.CO;LAW=E[:-2]+'law/';PA2=6998368;T,H=slice(0,8),slice(8,16);rd,kd,sx=MK.rd,MK.kd,MK.sx
def head(a):
    h=dict(mode='gen',kv2='signed',cvt='slope',ub=UB)
    if a=='Kr': return dict(h,plan='U8',cmp='U8a',plan2='A2',cmp2='A2',cmp2r='A2r',pb=PA2)
    return dict(h,plan='U8',cmp='U8h',plan2='DB7',cmp2='DB7_u2',pb=int(np.load(CO+'DB7x.npz')['bytes']))
# ---------------------------------------------------------------- constants
lg=lambda v:np.log(np.maximum(1+v,.2))
def grams(*n):
    G=[Q.gram(E+x) for x in n];t=[np.load(E+x+'.jsonl.gain.npz')['text'].tolist() for x in n];assert all(v==t[0] for v in t) and len(t[0])==16,('other texts',n);return G
def a2():
    z=dict(np.load(CO+'A2_cmp.npz').items());assert (z['ah']==0).all() and str(z['plan'])=='A2';return z
def widths(z):
    w=np.zeros((24,32),int)
    for q in(2,3,4,6,8):
        u=np.load(CO+f'U{q}u_cmp.npz');w[(u['bh'].astype(np.float32)==z['bh'])&(u['ch'].astype(np.float32)==z['ch'])&(w==0)]=q
    assert (w>0).all(),'A2_cmp is not the composed one';return w
def response(z):
    """log gain per log(1 + constant), [24, 32] for b and c"""
    w=widths(z);U={s:{q:Q.fit(Q.gram(LAW+f'U{q}{s}'))[0] for q in(2,3,4,6,8)} for s in('','u')};o=[]
    for i,k in((1,'bh'),(2,'ch')):
        b0,b1=(sum(np.where(w==q,U[s][q][...,i],0) for q in U[s]) for s in('','u'));v=np.log1p(z[k].astype(float));ok=np.abs(v)>.02;o.append(np.clip(np.where(ok,(lg(b1)-lg(b0))/np.where(ok,v,1),1),.5,4))
    return o
def select(f,g,z):
    """-> refit mask, shrink [b, c], log gain difference [b, c], left out with reasons"""
    x=np.load(CO+'RES78.npz')['A2F'];S=x<0;F,of=Q.fit(f[T]);Gm,og=Q.fit(g[T]);jk=lambda G,t:Q.fit(np.delete(G[T],t,0))[0];Jf,Jg=(np.stack([jk(G,t) for t in range(8)]) for G in(f,g));D=[];s=[];se=[]
    for i in(1,2):
        d=lg(F[...,i])-lg(Gm[...,i]);J=lg(Jf[...,i])-lg(Jg[...,i]);v=7/8*((J-J.mean(0))**2).sum(0);D.append(d);se.append(np.sqrt(v));s.append(np.maximum(0,1-v/np.maximum(d*d,1e-30)))
    clip=(z['bh']>=3)|(z['ch']>=3)|(z['bh']<=-.5)|(z['ch']<=-.5);noisy=(se[0]>.05)|(se[1]>.05);sing=~(of&og);ok=S&~(clip|noisy|sing)
    left=[(int(a),int(b),'bound' if clip[a,b] else 'noisy' if noisy[a,b] else 'singular') for a,b in np.argwhere(S&~ok)];return ok,s,D,left,x,F,Gm
def predict(n,h,f,g,z,e):
    """held texts: b, c, a of constants h [bh, ch] under two response models"""
    x=np.load(CO+'RES78.npz')['A2F'];S=x<0;F=Q.fit(f[H])[0];Gm=Q.fit(g[H])[0];u=Q.fit(Q.gram(E+'s142lu')[H])[0];r=None
    for m,ee in(('measured response e',e),('response 1',[1,1])):
        P=F.copy()
        for i,k in((1,'bh'),(2,'ch')): P[...,i]=np.expm1(lg(F[...,i])+ee[i-1]*(np.log1p(h[i-1])-np.log1p(z[k].astype(float))))
        for i,c in((1,'b'),(2,'c')):
            d=(P-Gm)[...,i];d0=(F-Gm)[...,i];print(f'[{n}] texts 8-15, {m}: predicted {c} - 8-bit stage, mean over the {int(S.sum())} heads with loss {d[S].mean():+.4f} (A2 {d0[S].mean():+.4f}; limit .03), median |difference| {np.median(np.abs(d[S])):.4f} (A2 {np.median(np.abs(d0[S])):.4f})')
    r=np.abs(Gm[...,0]-F[...,0]).sum()/np.abs(u[...,0]-F[...,0]).sum();print(f'[{n}] a: ah unchanged, predicted a = A2F\'s own; against the 8-bit stage, summed |difference| over plain 8 bit\'s: {r:.3f} over 768 heads, {np.abs(F-Gm)[S][:,0].sum()/np.abs(u-F)[S][:,0].sum():.3f} over the heads with loss (limit .25); mean a - a of the stage over them {(F-Gm)[S][:,0].mean():+.4f}')
def save(n,z,h,**kw):
    f=CO+f'{n}_cmp.npz';d=dict(ah=z['ah'],bh=h[0].astype(np.float32),ch=h[1].astype(np.float32),kap=z['kap'],tau=z['tau'],plan='A2')
    if os.path.exists(f): o=np.load(f);assert all(np.array_equal(o[k],d[k]) for k in('ah','bh','ch')),(f,'is there already with other values: not overwritten');print(f,'on file, equal')
    else: np.savez(f,**d,**kw);print('written',f)
def const(n='A2r'):
    z=a2();f,g=grams('s149lf','s149lg');e=response(z);ok,s,D,left,x,F,Gm=select(f,g,z);h=[]
    for i,k in enumerate(('bh','ch')):
        v=z[k].astype(float);h.append(np.where(ok,np.clip(np.expm1(np.log1p(v)-s[i]*D[i]/e[i]),-.5,3),v));d=(h[i]-v)[ok]
        print(f'[{n}] {k}: change over the {int(ok.sum())} refitted heads, percentiles 5 50 95 {np.percentile(d,(5,50,95)).round(3).tolist()}; response e 5 50 95 {np.percentile(e[i][ok],(5,50,95)).round(2).tolist()}; shrink 5 50 {np.percentile(s[i][ok],(5,50)).round(3).tolist()}; at a bound after {int((ok&((h[i]>=3)|(h[i]<=-.5))).sum())}')
    print(f'[{n}] heads with loss {int((x<0).sum())}; left at A2\'s constants among them {len(left)}: {left}');print(f'[{n}] the heads named in the order, extra loss x of each (0 = no loss, not refitted):',[(h_,float(x[h_])) for h_ in((0,21),(6,30),(0,31),(12,20))])
    save(n,z,h,refit=ok);predict(n,h,f,g,z,e)
    if not os.path.exists(CO+'DB7x.npz'): db7()
def db7():
    import torch;p=torch.load(A_+'E-0189/plans/DB7.pt',weights_only=False,map_location='cpu')['plan'];w=np.stack([np.asarray(p[k][0]) for k in sorted(p)]).astype(int);B=int(sum(b*2048+256+(1024 if b==2 else 256) for b in w.ravel())+8*264*768+96)
    F=sorted(glob.glob(A_+'E-0187/out/rec/rec_cal_*.jsonl.rec_*_R0.pt'));F=F[::max(1,len(F)//8)][:8];X=np.zeros((24,32));n=0
    for f in F:
        g=torch.load(f,map_location='cpu',weights_only=False,mmap=True)['inputs']['g'].float();assert g.shape[1:]==(24,32);X+=(g.exp()-1).double().sum(0).numpy();n+=len(g)
    X/=n;np.savez(CO+'DB7x.npz',x=X,bytes=B,tokens=n,files=[os.path.basename(f) for f in F]);u,c=np.unique(w,return_counts=True)
    print(f'DB7: widths {dict(zip(u.tolist(),c.tolist()))}, state {B} B (HX1017 {PBH}, A2 {PA2}); doubled decay over {n} recorded tokens of {len(F)} texts: one more application of each head\'s decay a write, sum over heads {X.sum():.3f} (A2F {np.load(CO+"RES78.npz")["A2F"].sum():.3f}), mean {X.mean():.5f}, median {np.median(X):.5f}, lowest {X.min():.4f}, heads below -.01: {int((X<-.01).sum())}')
def const2(p='A2r',n='A2r2'):
    z=a2();f,g,r=grams('s149lf','s149lg','s153l'+p);e=response(z);ok,s,D,left,x,F,Gm=select(f,g,z);q=np.load(CO+p+'_cmp.npz');P=Q.fit(r[T])[0];h=[]
    for i,k in enumerate(('bh','ch')):
        v0,v1=np.log1p(z[k].astype(float)),np.log1p(q[k].astype(float));d=v1-v0;big=np.abs(d)>.02;ee=np.clip(np.where(big,(lg(P[...,i+1])-lg(F[...,i+1]))/np.where(big,d,1),e[i]),.5,4)
        h.append(np.where(ok,np.clip(np.expm1(v1-(lg(P[...,i+1])-lg(Gm[...,i+1]))/ee),-.5,3),z[k]));print(f'[{n}] {k}: measured response 5 50 95 {np.percentile(ee[ok&big],(5,50,95)).round(2).tolist()} (assumed {np.median(e[i][ok]):.2f})')
    save(n,z,h,refit=ok)
# ---------------------------------------------------------------- specs
def lawspec(n='A2r'):
    d=rd('s149lf');assert len(d['rows'])==48 and all(x['meta']['res']=='A2F' and x['meta']['gate']==0 for x in d['rows']);json.dump(dict(plan='A2',cmp=n,rows=d['rows']),open(R+f's153l{n}.json','w'));print('s153l'+n,'A2',n,48,'rows, extra loss on')
    e=rd('s149ln');assert all(x['meta']['res']=='NONE' for x in e['rows'])
    for k,v in(('d',1),('b',0)): json.dump(dict(plan='DB7',cmp='DB7_u2',rows=[dict(x,meta=dict(x['meta'],dbl=v)) for x in e['rows']]),open(R+f's153l{k}.json','w'));print('s153l'+k,'DB7 DB7_u2 dbl',v,48,'rows')
def fits(x,a,pb):
    p=len(x['prompt_ids']);F=MK.simJ('HKs',p,p+x['n_end'],x['meta']['M'],pb);assert None not in F.values(),(x['rid'],'does not fit with',pb);return F
def go():
    w=lambda X:[(x['group'],x['seed'],x['prompt_ids'],x['meta']['M'],x['n_end'],x['rid'][-1]) for x in X]
    for a in('Kr','KD'):
        h=head(a);N=[];lo=al=0;two=[]
        for f in sorted(glob.glob(R+'bd49bKA_[0-9][0-9].json')):
            n=f[-7:-5];d=json.load(open(f));assert w(rd('bd40bK_'+n)['rows'])==w(d['rows']),'K and KA have other rows';assert (d['plan'],d['cmp'],d['plan2'],d['cmp2'],d['pb'],d['ub'])==('U8','U8a','A2','A2',PA2,UB);O=[]
            for x in d['rows']:
                assert kd(x)=='HKs' and not x['hist'] and x['sched']==[[1,['rsr']]];F=fits(x,a,h['pb']);F0=fits(x,a,PBH);lo+=sum(F[q][0]!=F0[q][0] for q in F);al+=len(F);p=len(x['prompt_ids']);two.append(next((q-p for q,v in F.items() if v[0][2]),0))
                m=dict(x['meta'],label='step153' if a=='Kr' else 'step150',arm=f'd53b{a}',plan=h['plan2'],res='A2F' if a=='Kr' else 'NONE',gate=1,dbl=int(a=='KD'))
                O.append(dict(x,rid=f"{x['group']}_53b{a}{x['rid'][-1]}",meta=m))
            json.dump(dict(h,rows=O),open(R+f'bd53b{a}_{n}.json','w'));N.append(len(O))
        assert N==[len(rd(f'bd49bKA_{k:02d}')['rows']) for k in range(8)] and sum(N)==400
        print(f"bd53b{a}_00..07 rows {N}, end plan {h['plan2']} {h['pb']} B, limits of arm K; block widths of K (HX1017's bytes {PBH}) at all but {lo} of {al} tokens; every text fits at every token | first lowering to 2 bit at written token",M.rng(two))
def smoke():
    B=rd('s149')['rows'];assert len(B)==6;far=1<<40;b4,b2=MK.b4,MK.b2
    Ms=[far,PA2+WIN+6*b4+1000,PA2+WIN+8*b2+1000,far,far,PA2+WIN+(MK.blk(len(B[5]['prompt_ids']))+8)*b4+1000]
    S=[dict(x,rid=f'{i}_HKs',meta=dict(x['meta'],arm='s153',j='HKs',M=m,dbl=0)) for i,(x,m) in enumerate(zip(B,Ms))]
    for i,x in enumerate(S):
        F=fits(x,'Kr',PA2);G=fits(x,'KD',head('KD')['pb']);v=list(F.values())[-1];print(x['rid'],'prompt',len(x['prompt_ids']),'forced',len(x['hist']),'steps',x['n_end'],'limit',x['meta']['M'],'blocks at 4 / 3 / 2 bit at the end: KAr',v[0],'KD',list(G.values())[-1][0])
    w=lambda n,h,X:json.dump(dict(h,rows=X),open(R+n+'.json','w'));ka=head('Kr');k={q:v for q,v in ka.items() if q!='cmp2r'}
    C_=[dict(x,hist=[1]*40+[TE]+[1]*29,t_b=70,n_end=80) if x['hist'] else dict(x,n_end=60) for x in S];C_=[dict(x,meta=dict(x['meta'],M=far)) for x in C_];w('s153c',ka,C_);w('s153cd',head('KD'),[dict(x,meta=dict(x['meta'],res='NONE',dbl=1)) for x in C_])
    w('s153',ka,S);w('s153z',dict(ka,cmp2r='A2'),S);w('s153k',k,S);w('s153d',head('KD'),[dict(x,meta=dict(x['meta'],res='NONE',dbl=1)) for x in S])
def ledger():
    import joint153 as J;s=J.text()[0];s0=open(os.path.join(os.path.dirname(J.text()[1]),'joint144.py')).read();q=lambda s:s[s.index("HB=lambda j,w:"):s.index("# ------",s.index("HB=lambda j,w:"))];assert q(s)==q(s0);print('Row and byte table of joint153.py = the text of joint144.py')
    for a,pb in(('KAr',PA2),('KD',head('KD')['pb'])): print(a,'bytes of the end plan',pb);MK.setpb(pb);Z.ledger();MK.setpb(PBH)
# ---------------------------------------------------------------- checks
NAME=MK.NAME
def check(q,d):
    """mk149.check (ledger = formula, the loss against the row's own tokens) + the constants' counts + against the arm as it ran"""
    t=MK.check(q,d);n=NAME[0];x0=d['rows'][0]['meta']
    if os.path.exists(E+n+'.jsonl.xr.npz') and ('cmp2r' in d or any(x['meta'].get('dbl') for x in d['rows'])):
        r=dict(np.load(E+n+'.jsonl.xr.npz').items());l=np.load(E+n+'.jsonl.loss.npz');assert r['rids'].tolist()==[x['rid'] for x in d['rows']] and str(r['cmp2r'])==d.get('cmp2r','')
        if 'cmp2r' in d: assert (r['acc']==l['want'][1][None]).all(),'writes under cmp2r';print(f"   constants {d['cmp2r']} in the {int(l['want'][1].sum())} writes under the extra loss, {d['cmp2']} from the write of </think> on: counts in all 24 layers PASS")
        if any(r['dbl']): assert r['dbl'].tolist()==[x['meta']['dbl'] for x in d['rows']] and (r['n'][r['dbl']>0]>0).all();y=r['dec'][:,r['dbl']>0].sum(1)/r['n'][r['dbl']>0].sum();print(f"   doubled decay at {int(r['n'].sum())} decoded tokens: added loss a write, sum over heads {y.sum():.3f} (from the recorded texts {np.load(CO+'DB7x.npz')['x'].sum():.3f}) PASS")
    if x0['arm'][:3]=='d53' and not d['rows'][0]['hist']:
        a=x0['arm'][4:];H_=MK.runs(*(('49','b','KA') if a=='Kr' else ('40','b','K')));m=u=o=0;df=[]
        for i_,x in enumerate(d['rows']):
            g=f"{x['group']}_{x['rid'][-1]}"
            if g not in H_: continue
            z,i=H_[g];p=len(x['prompt_ids']);la=min(int(q['last'][i_]),int(z['last'][i]));k=slice(p+1,la+1);assert z['M'][i]==x['meta']['M'] and z['plen'][i]==p;w=(q['pw'][i_,k]!=z['pw'][i,k]).any(1);D=q['ledger'][i_,k].astype(np.int64)-z['ledger'][i,k]
            if a=='Kr': assert not w.any() and not D.any(),(x['rid'],'ledger against KA as run')
            o+=int(w.sum());u+=k.stop-k.start;m+=1
        print(f"   against {'KA' if a=='Kr' else 'K'} as it ran: {m} of {len(d['rows'])} rows on file, widths equal at {u-o} of {u} common tokens"+('' if a=='Kr' else f' (DB7 state {head("KD")["pb"]} B against {PBH} B)'))
    return t
def gcheck(q,d):
    a=d['rows'][0]['meta']['arm'];NAME[0]=next(os.path.basename(f)[1:-5] for f in sorted(glob.glob(R+f'b{a}_[0-9][0-9].json')) if [x['rid'] for x in json.load(open(f))['rows']]==[x['rid'] for x in d['rows']]);return check(q,d)
M.check=gcheck
def same():
    G={};bad=0;X={n:rd(n)['rows'] for n in('s153','s153z','s153k','s153d')};Qn={n:dict(np.load(E+n+'.jsonl.j107.npz').items()) for n in X}
    for n in X:
        for l in open(E+n+'.jsonl'): r=json.loads(l);G[n,int(r['rid'][0])]=(list(r['gen']),r['st'])
    def say(w,ok):
        nonlocal bad
        bad+=not ok;print(w,'PASS' if ok else 'FAIL')
    for i,x in enumerate(X['s153']):
        a,b=G['s153z',i],G['s153k',i];say(f"(i) {x['rid']}: joint153.py with cmp2r = A2 = joint149.py (arm KA): {len(a[0])} / {len(b[0])} tokens ({len(x['hist'])} forced), {len(a[1])} step records:",a==b and len(a[1])==len(a[0])-1>=8)
    say('(i) ledger, widths and prompt slopes of the two equal:',all((Qn['s153z'][k]==Qn['s153k'][k]).all() for k in('ledger','pw','n2','state','last')) and (np.load(E+'s153z.jsonl.ph.npz')['s']==np.load(E+'s153k.jsonl.ph.npz')['s']).all())
    say('(ii) A2r changes the run while thinking (step records differ) in every row:',all(G['s153',i][1]!=G['s153z',i][1] for i in range(6)))
    r=np.load(E+'s153.jsonl.xr.npz');l=np.load(E+'s153.jsonl.loss.npz');w=Qn['s153']['last']-np.array([len(x['prompt_ids']) for x in X['s153']]);say(f"(ii) writes under A2r = writes under the loss {r['acc'][0].tolist()}; writes under A2 after </think> {(w-l['want'][1]).tolist()} (rows 0-2 must have some):",(r['acc']==l['want'][1][None]).all() and ((w-l['want'][1])[:3]>50).all() and (r['acc'][0][:3]>100).all())
    d=np.load(E+'s153d.jsonl.xr.npz');y=d['dec'].sum(1)/d['n'].sum();say(f"(iii) KD: doubled decay at {int(d['n'].sum())} decoded tokens of {int(d['dbl'].sum())} rows, added loss a write summed over heads {y.sum():.3f}; runs differ from KAr's:",(d['dbl']==1).all() and (d['n']>0).all() and y.sum()<-1 and all(G['s153d',i][1]!=G['s153k',i][1] for i in range(6)));sys.exit(bool(bad))
def law(n='A2r'):
    x=np.load(CO+'RES78.npz')['A2F'];S=x<0;r,g,f=grams('s153l'+n,'s149lg','s149lf');u=Q.gram(E+'s142lu');bad=False
    for nm,sl in(('texts 8-15 (the verdict)',H),('texts 0-7 (fit)',T),('all 16',slice(None))):
        L={k:Q.fit(v[sl])[0] for k,v in dict(r=r,g=g,f=f,u=u).items()};d=(L['r']-L['g'])[S];d0=(L['f']-L['g'])[S];ra=np.abs(L['g']-L['r'])[...,0].sum()/np.abs(L['u']-L['r'])[...,0].sum();ok=abs(d[:,1].mean())<=.03 and abs(d[:,2].mean())<=.03 and ra<=.25      # a: mk149.law's measure with A2r's law where A2F's stood
        print(f"{n} {nm}: {int(S.sum())} heads with loss, mean b - stage {d[:,1].mean():+.4f} (A2 {d0[:,1].mean():+.4f}), c {d[:,2].mean():+.4f} (A2 {d0[:,2].mean():+.4f}), limit .03; a: distance to the 8-bit stage {ra:.3f} of plain 8 bit's (A2 {np.abs(L['g']-L['f'])[...,0].sum()/np.abs(L['u']-L['f'])[...,0].sum():.3f}), limit .25; against A2F's own a {np.abs(L['r']-L['f'])[S][:,0].sum()/np.abs(L['u']-L['f'])[S][:,0].sum():.3f} over those heads; median |b, c difference| {np.median(np.abs(d[:,1:]),0).round(4).tolist()}"+(f"  {'PASS' if ok else 'FAIL'}" if sl==H else ''))
        if sl==H: bad=not ok
    print(f'S153 LAW {n}','FAIL' if bad else 'PASS')
    if all(os.path.exists(E+q+'.jsonl.gain.npz') for q in('s153ld','s153lb')):
        d,b=grams('s153ld','s153lb');X_=np.load(CO+'DB7x.npz')['x'];G2=lambda n_:np.load(E+n_+'.jsonl.gain.npz')['gram2'].astype(float);ld,lb=(Q.fit(v)[0] for v in(d,b));l2=Q.fit(G2('s153ld'))[0]
        print(f"KD codec (report only; DB7 + DB7_u2, 16 texts): against the ORIGINAL decay, doubled - not: a summed over heads {(ld-lb)[...,0].sum():.3f} (predicted from the gates {X_.sum():.3f}, per head r {np.corrcoef((ld-lb)[...,0].ravel(),X_.ravel())[0,1]:.3f}), mean b {(ld-lb)[...,1].mean():+.4f}, c {(ld-lb)[...,2].mean():+.4f}")
        for nm,l in(('doubled, against its own doubled target',l2),('not doubled',lb)): print(f"   {nm}: a sum {l[...,0].sum():.3f}, b mean {l[...,1].mean():+.4f} median |b| {np.median(np.abs(l[...,1])):.4f}, c mean {l[...,2].mean():+.4f} median |c| {np.median(np.abs(l[...,2])):.4f}")
    sys.exit(int(bad))
def old(f,a=None):
    s=inspect.getsource(getattr(Z,f)).replace('d44','d53').replace('mk144.py','mk153.py').replace('run144.sh','run153.sh');assert s.count('d53')>=2;ns=dict(vars(Z));ns['head']=lambda *_:head(a);exec(s,ns);return ns[f]
if __name__=='__main__':
    w,*v=sys.argv[1:]
    if w=='check':
        bad=0
        for n in v:
            NAME[0]=n[1:] if n[0]=='b' else n
            try: k=check(dict(np.load(E+NAME[0]+'.jsonl.j107.npz').items()),rd(n));print(n,f'bytes and widths equal the formula at every token ({k}), never over the limit PASS')
            except AssertionError as e: print(n,'FAIL',e);bad=1
        sys.exit(bad)
    if w in('end','end1','grade','grade1'):
        a=v[0];assert a in('bKr','bKD');one=w.endswith('1');old(w.rstrip('1'),a[1:])(a,one)
    else: dict(const=const,const2=const2,lawspec=lawspec,go=go,smoke=smoke,ledger=ledger,same=same,law=law)[w](*v)
