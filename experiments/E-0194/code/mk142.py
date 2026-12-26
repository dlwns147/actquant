"""mk142.py (container, CPU; go / smoke / end / check / same: host too): step 142 (review 1227-0345), arms whose state keeps the mean law of HX1017 + HX1017_u2: S8 = S8L, plan U8 + U8h for the whole text, S35 = S35L (plan and constants still to be made). Ledger, formula, checks: mk139u.py, imported
  const   U8h_cmp.npz (E-0191/out/coef). One write: M' = (1 + a) M0 + (1 + b) D + (1 + c) E + noise (cmp191.py). On record, same 16 texts: a8 b8 c8 of plan U8 WITHOUT constants (E-0194/law/U8), a* b* c* of HX1017 with HX1017_u2 (E-0191/calls/law_out/HX1017_u2)
            ah = (a* - a8) / (1 + b8),   1 + bh = (1 + b*) / (1 + b8),   1 + ch = (1 + c*) / (1 + c8)
          command X' = T + ah M0 + bh D + ch E as for every other plan. a* as measured (a* > 0 -> 0); b*, c* shrunk per head by max(0, 1 - se^2 / x^2), se = jackknife over texts: raw they are mostly noise and predict other texts worse than 0
          kap 127 in place of .5: the command may move a code over the whole 8-bit range; at half a step a loss of 5 % could not be written
          ph = slope of ONE encode of a whole state by HX1017's codec (9 recorded texts, 45 states, dev142/p_*.npy) over that of U8: the prompt is encoded once every 128 tokens, WITHOUT ah bh ch, so its loss needs a factor of its own (joint142.py)
  go ARM      bd42S8_{00..06} from bd15AL_*: arm, rid suffix, plan, cmp, real only (pb = bytes charged = HX1017's)     fl: bd42FL_{00..06} from bd39FH_* (in-cap arm, NOT run first; driver joint142fl.py)
  smoke       s142 (S8, 6 rows of one text), s142a (joint142.py, U8 + U8u), s142c (joint142.py, HX1017 + HX1017_u2), s142b (joint139us.py, spec of s139us), s142l{h,u,w}     end ARM: e35_d42ARM (= mk139u.py end)
  check SPEC..: ledger = formula at every token; bd42*: also = the ledger of d15AL_* on file at every token both texts have     kv: lowering times of all rows by the formula against d15AL on file
  same        joint142.py U8u, 8 bit throughout = joint139us.py row 0; joint142.py HX1017 = joint139us.py rows 2, 3 (LzO)     law: LAW PASS and GAIN PASS for S8, told apart"""
import os,sys,json,glob,numpy as np
import mk139u as M
from mk139u import R,E,K7,CO,CAP,rd,npz,checkq
PX=os.path.dirname(os.path.abspath(__file__))+'/../../';LAW=E[:-2]+'law/';HL=PX+'E-0191/calls/law_out/HX1017_u2';NAME='abc';ARM=dict(h=('HX1017','HX1017_u2'),u=('U8','U8u'),w=('U8','U8h'))
sys.path.append(PX+'E-0191/code')
def gram(f): return np.load(f+'.jsonl.gain.npz')['gram'].astype(float)
def fit(G):
    import mkcmp;return mkcmp.fit(G.sum(0))
def shrunk(G):
    x=fit(G)[0];n=len(G);J=np.stack([fit(np.delete(G,t,0))[0] for t in range(n)]);return x*np.maximum(0,1-(n-1)/n*((J-J.mean(0))**2).sum(0)/np.maximum(x**2,1e-30))
def widths():
    import torch;p=torch.load(E[:-len('E-0194/b/')]+'E-0183/plans/HX1017.pt',weights_only=False,map_location='cpu')['plan'];return np.stack([np.asarray(p[k][0]) for k in sorted(p)]).astype(int)
def const():
    G=gram(HL);raw,o=fit(G);u,o8=fit(gram(LAW+'U8'));uu=fit(gram(LAW+'U8u'))[0];t=shrunk(G);t[...,0]=np.minimum(raw[...,0],0);w=widths();off=~o|~o8|(u[...,:2]<-.5).any(-1);g=1+u[...,1]
    h=np.stack([(t[...,0]-u[...,0])/g,(1+t[...,1])/g-1,(1+t[...,2])/(1+u[...,2])-1],-1);h[off]=0;p=np.stack([u[...,0]+g*h[...,0],g*(1+h[...,1])-1,(1+u[...,2])*(1+h[...,2])-1],-1)
    q=np.concatenate([np.load(E[:-2]+f'dev142/p_{i}.npy') for i in range(3)]);m=q.reshape(-1,2,24,32).mean(0);ph=np.minimum(m[0]/np.maximum(m[1],1e-6),1);assert np.isfinite(h).all() and np.isfinite(ph).all() and h.shape==(24,32,3) and .5<ph.min()
    np.savez(CO+'U8h_cmp.npz',ah=h[...,0],bh=h[...,1],ch=h[...,2],kap=127.,tau=.05,plan='U8',ph=ph,target=t,raw=raw,law8=u);print('written',CO+'U8h_cmp.npz')
    print('not reachable, constants 0 (the plain 8-bit codec itself does not hold them):',[(int(a),int(b),'HX %.3f U8 %.3f'%(raw[a,b,0],u[a,b,0])) for a,b in np.argwhere(off)]);print('a* > 0 set to 0:',int((raw[...,0]>0).sum()),'heads, sum %.3f, max %.4f'%(raw[...,0].clip(0).sum(),raw[...,0].max()))
    print('ah min %.3f, heads below -.1: %d; bh %.3f to %.3f; ch %.3f to %.3f; ph %.3f to %.3f, sum of 1 - ph %.1f'%(h[...,0].min(),(h[...,0]<-.1).sum(),h[...,1].min(),h[...,1].max(),h[...,2].min(),h[...,2].max(),ph.min(),ph.max(),(1-ph).sum()))
    for i,n in enumerate(NAME): d=np.abs(p[...,i]-raw[...,i]);e=np.abs(uu[...,i]-raw[...,i]);print(f'{n}: |predicted U8h - measured HX| sum {d.sum():.3f} median {np.median(d):.5f} largest {d.max():.4f}; U8u - HX sum {e.sum():.3f} median {np.median(e):.5f} largest {e.max():.4f}; predicted - target largest {np.abs(p-t)[~off][:,i].max():.1e}')
    for b in(2,3,4,6,8): z=w==b;print(f'{b} bit in HX1017, {z.sum()} heads: mean a HX {raw[z][:,0].mean():.4f}, U8h predicted {p[z][:,0].mean():.4f}, U8u {uu[z][:,0].mean():.4f}; mean ph {ph[z].mean():.4f}')
def head(d,**k): return {x:v for x,v in (d|k).items() if x!='rows'}
def put(n,h,rows): json.dump(dict(h,rows=rows),open(R+n+'.json','w'));print(n,len(rows),'rows',h['cmp'])
def fl():
    N=0
    for k in range(7):
        d=rd(f'bd39FH_{k:02d}');assert d['cmp']=='U8u' and all(x['rid']==x['group']+'_39FH' and x['meta']['arm']=='d39FH' for x in d['rows']);rows=[dict(x,rid=x['group']+'_42FL',meta=dict(x['meta'],arm='d42FL')) for x in d['rows']];put(f'bd42FL_{k:02d}',head(d,cmp='U8h'),rows);N+=len(rows)
        e=rd(f'bd42FL_{k:02d}');assert head(d,cmp=0)==head(e,cmp=0) and [dict(x,rid=0,meta=dict(x['meta'],arm=0)) for x in d['rows']]==[dict(x,rid=0,meta=dict(x['meta'],arm=0)) for x in e['rows']]
    assert N==410;print('all other fields equal those of bd39FH_*, order kept, 410 rows')
AR=dict(S8=('U8','U8h',14598240))
def go(a):
    p,c,real=AR[a];N=0;f=lambda x:dict(x,rid=0,meta=dict(x['meta'],arm=0))
    for k in range(7):
        d=rd(f'bd15AL_{k:02d}');assert (d['plan'],d['cmp'],d['pb'])==('HX1017','HX1017_u2',6997856) and all(x['rid']==x['group']+'_AL' and x['meta']['arm']=='d15AL' and x['meta']['j']=='LzO' for x in d['rows']);put(f'bd42{a}_{k:02d}',head(d,plan=p,cmp=c,real=real),[dict(x,rid=x['group']+'_42'+a,meta=dict(x['meta'],arm='d42'+a)) for x in d['rows']]);N+=len(d['rows'])
        e=rd(f'bd42{a}_{k:02d}');assert [f(x) for x in d['rows']]==[f(x) for x in e['rows']] and head(e,plan=0,cmp=0,real=0)==head(d,plan=0,cmp=0,real=0)
    assert N==410;print(a,'all other fields equal those of bd15AL_*, order kept, 410 rows; state takes',real,'B, charged 6997856 B')
def smoke():
    b=rd('s139us');put('s142b',head(b),b['rows']);r=b['rows'];o=lambda i,x:dict(x,rid=f'{i}_LzO',meta=dict(x['meta'],j='LzO',arm='s142'));Q=[o(i,r[3 if i==3 else 2]) for i in range(6)];h=dict(mode='gen',pb=6997856,kv2='signed',cvt='slope')
    for n,(p,c,x) in dict(s142=AR['S8'],s142a=('U8','U8u',14598240),s142c=('HX1017','HX1017_u2',6997856)).items(): put(n,dict(h,plan=p,cmp=c,real=x),Q)
    cal=rd('sp_HX1017')['rows'];NT=1392;no={tuple(r['prompt_ids']) for r in cal};G=[r for r in map(json.loads,open(E[:-len('E-0194/b/')]+'E-0190/out/d/EE_0.jsonl')) if tuple(r['prompt_ids']) not in no and len(r['gen'])>=NT];A=sorted((r for r in G if 248069 in r['gen'][:NT-30]),key=lambda r:r['group'])[:5];B=sorted((r for r in G if 248069 not in r['gen']),key=lambda r:(-len(r['prompt_ids']),r['group']))[:16-len(A)];assert len(A)==5 and len(B)==11
    rows=[dict(cal[i],rid=f"{r['group']}_{a}",group=r['group'],prompt_ids=r['prompt_ids'],hist=r['gen'][:NT],n_end=NT,meta=dict(arm=a,src='EE',text=r['group'],inj=NT)) for r in A+B for i,a in enumerate('PTX')];print('law texts (exact state, non-benchmark, none used for the constants):',[r['group'] for r in A],'with an answer inside,',[(r['group'],len(r['prompt_ids'])) for r in B])
    for k,(p,c) in ARM.items(): put('s142l'+k,dict(plan=p,cmp=c),rows)
def al(k): return M.npz(f'bd15AL_{k:02d}'),rd(f'bd15AL_{k:02d}')
def kv():
    n=t=0
    for k in range(7):
        q,d=al(k);e=rd(f'bd42S8_{k:02d}')
        for r,(x,y) in enumerate(zip(d['rows'],e['rows'])):
            p=len(y['prompt_ids']);la=int(q['last'][r]);F=M.simU('LzO',p,p+CAP,y['meta']['M'],e['pb'],M.b2of(e));assert str(q['rids'][r])==x['rid'];n+=1
            for z in range(p+1,la+1): assert q['ledger'][r,z]==F[z][2] and q['n2'][r,z]==F[z][1],(x['rid'],z);t+=1
    print('kv: bytes charged and number of 2-bit blocks of bd42S8_* by the formula = those of d15AL as run, at every token:',n,'rows',t,'tokens PASS')
def check(names):
    bad=M.check(names)
    for n in names:
        if not n.startswith('bd42S'): continue
        q=npz(n);z,_=al(int(n[-2:]));ok=1;c=0
        for r in range(len(q['last'])): u=slice(int(q['plen'][r])+1,min(int(q['last'][r]),int(z['last'][r]))+1);ok&=bool((q['ledger'][r,u]==z['ledger'][r,u]).all() and (q['n2'][r,u]==z['n2'][r,u]).all() and q['plen'][r]==z['plen'][r]);c+=u.stop-u.start
        print(n,'KV lowering equal to d15AL as run,',c,'tokens','PASS' if ok else 'FAIL');bad+=not ok
    return bad
def end(a):
    o=[];h=None;N=0;TE=K7.TE
    for k in range(7):
        n=f'bd42{a}_{k:02d}';d=rd(n);h=head(d);f=E+n[1:]+'.jsonl';open(f+'.info.json').close();S={x['group']:x for x in d['rows']};Z={r['group']:r for r in K7.slim(f)};assert set(Z)==set(S)
        for g,x in S.items():
            r=Z[g];y=list(r['gen']);N+=1;assert r['stopped'] or len(y)==CAP
            if not r['stopped'] or TE in y: continue
            assert y[-1] in(248046,248044);y[-1]=TE;x.update(rid=x['rid']+'e',hist=y,t_b=len(y),after='free');o.append(x)
    assert N==410;print(a,len(o),'of',N,'ended inside the thinking');o and put(f'e35_d42{a}',h,o)
def same():
    V=M.V;V.bad=0;h,a,c,b=[M.G(x) for x in('s142','s142a','s142c','s142b')]
    for s,x,y in(('U8 + U8u, 8 bit throughout: joint142.py = joint139us.py',a[0],b[0]),('HX1017, unreachable cap: joint142.py = joint139us.py',c[2],b[2]),('HX1017, small cap: joint142.py = joint139us.py',c[3],b[3])):
        ok=x['gen'][:1200]==y['gen'][:1200] and x['st'][:1199]==y['st'][:1199] and (len(x['gen'])==len(y['gen']));V.bad+=not ok;print(s,len(x['gen']),'tokens and all log-probabilities','PASS' if ok else 'FAIL')
    x=h[0]['st']!=a[0]['st'];V.bad+=not x;print('U8h changes the run against U8u:',x);s=[(lambda z:(z[...,0]/z[...,1].clip(1e-300))[0])(np.load(E+n+'.jsonl.ph.npz')['s']) for n in('s142','s142a','s142c')];d,e=np.abs(s[0]-s[2]).sum(),np.abs(s[1]-s[2]).sum();print(f'prompt encodes of this text, slope on the exact target: sum over heads |U8h - HX1017| {d:.2f}, |U8u - HX1017| {e:.2f}; sum of 1 - slope U8h {(1-s[0]).sum():.2f}, HX1017 {(1-s[2]).sum():.2f}','PASS' if d<.5*e else 'FAIL');V.bad+=not d<.5*e;return V.bad
def law():
    L={k:fit(gram(E+'s142l'+k))[0] for k in ARM};bad=0
    for i,n in enumerate(NAME):
        x={k:L[k][...,i] for k in L};s={k:np.abs(x[k]-x['h']) for k in'uw'};print(f'{n} ({("retention - 1","gain of the decay part - 1","gain of new content - 1")[i]}): '+'; '.join(f'{ARM[k][1]} against HX1017_u2: r {np.corrcoef(x[k].ravel(),x["h"].ravel())[0,1]:.3f}, |difference| sum {s[k].sum():.2f} median {np.median(s[k]):.5f} largest {s[k].max():.4f} at {tuple(map(int,np.unravel_index(s[k].argmax(),s[k].shape)))}' for k in'uw'))
        if i==0: ok=s['w'].sum()<.25*s['u'].sum();bad=not ok;print(f'  summed |difference| of a: ratio {s["w"].sum()/s["u"].sum():.3f}, limit .25','PASS' if ok else 'FAIL')
    g=[(np.median(np.abs(L['w'][...,i]-L['h'][...,i])),(L['w'][...,i]-L['h'][...,i]).mean()) for i in(1,2)];gk=all(x<.01 and abs(y)<.01 for x,y in g);bad+=not gk;print('  gain of new content (b, c), U8h - HX1017: median |difference|, mean difference',np.round(g,5).tolist(),'limit .01 each; heads further than .1 apart',[int((np.abs(L['w'][...,i]-L['h'][...,i])>.1).sum()) for i in(1,2)],'(U8u:',[int((np.abs(L['u'][...,i]-L['h'][...,i])>.1).sum()) for i in(1,2)],')','PASS' if gk else 'FAIL');print('S8 LAW','PASS' if ok else 'FAIL','| S8 GAIN','PASS' if gk else 'FAIL')
    t=np.load(CO+'U8h_cmp.npz')['target'];d=np.abs(L['w']-t).sum((0,1));print('law measured with U8h against its own target (codec error alone): sums a b c',d.round(3).tolist());z=np.load(E+'s142lw.jsonl.cmp.npz')['s'];print('share of writes in which the brake put the deployed codes back, U8h: mean %.5f, largest head %.4f'%((z[...,1]/z[...,0].clip(1)).mean(),(z[...,1]/z[...,0].clip(1)).max()));return int(bad)
if __name__=='__main__':
    c,a=(sys.argv+[''])[1],sys.argv[2:];f=dict(const=const,go=lambda:[go(x) for x in a] and 0,fl=fl,kv=kv,smoke=smoke,end=lambda:[end(x) for x in a] and 0,same=same,law=law,check=lambda:check(a));assert c in f,__doc__;sys.exit(1 if f[c]() else 0)
