"""con159b.py (host, numpy): step 159 B, constants with which 6 and 4 bit hold the law of the last plan (HX1017 + HX1017_u2), law check spec and verdict
  One write: M' = (1 + a) M0 + (1 + b) D + (1 + c) E + noise. Target a*, b*, c* = 'target' of U8h_cmp.npz (mk142.const: the measured law of the last plan; a* > 0 -> 0, b*, c* shrunk for noise), the target of the 8-bit stage too. Laws: E-0194/law/U{w}, U{w}u, 16 texts each.
  THE LOSS GOES THROUGH THE SCALES, not through ah: the stored matrix times 1 + x before the write (column scales in place, no bytes; rcmp78 / joint149's way). ah on a 4-bit grid moves an element by less than half a step and only .69 of it arrives (rep159b.py, closed loop on recorded inputs, 570 heads); by the scales 1.00 arrives at both widths.
      x = min(0, (1 + a*) / (1 + a_u) - 1)          a_u, b_u, c_u = law with the constants U{w}u
      1 + bh = (1 + bh_u) (1 + b*) / (1 + b_u) / (1 + x)      the scaled matrix loses (1 + x) of D too
      1 + ch = (1 + ch_u) (1 + c*) / (1 + c_u)      both in [.5, 4], response 1 (measured in step 39: median .93 to 1.05);  ah = 0
      kap (how far a code may be moved, in steps) 127 at 6 bit, .5 at 4 bit: the better of the two in the closed loop at each width (1/4 of the heads on each of two texts; b off by .010 to .014 against .019 to .020 at 6 bit, .030 to .035 against .037 to .043 at 4 bit)
  NOT SERVED (use = 0): last width not below w; the plain codec loses more than half of the old content or of a change (a or b < -.5) or a singular fit; the scales would have to add content (a* above a_u by more than .01); bh or ch at a bound. Such a head stays at the width above until its next step
  const            U6h_cmp.npz, U4h_cmp.npz (E-0191/out/coef), use159b.json (code; both lists)
  spec             s159lU6, s159lU4 (law of the two, law159b.py), s159lh (HX1017 + HX1017_u2 again on the same texts), s159lU6v, s159lU4v, s159lhv (the 16 unused texts of mk153u.py)
  law [v]          verdict with frozen limits (LIM below); v = on the unused texts
  refit            one secant step per head on the measured law of s159lU{w} -> U{w}h2_cmp.npz (only if the verdict fails), then lawspec2"""
import os,sys,json,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(os.path.join(HERE,'..','..','E-0191','code'))
import mkcmp
A_=next(p for p in('/data-store1/leesangjun/SSD/SJ/actquant_rloop/','/SSD/actquant_rloop/') if os.path.isdir(p+'E-0191/out/coef'));CO=A_+'E-0191/out/coef/';LAW=A_+'E-0194/law/';R=A_+'E-0191/specs/';E=A_+'E-0194/b/'
gram=lambda f:np.load(f+'.jsonl.gain.npz')['gram'].astype(float)
fit=lambda G:mkcmp.fit(G.sum(0))
WL=np.array(json.load(open(HERE+'/wid158.json'))['HX1017']).reshape(24,32);WID=(6,4)
def make(w):
    t=np.load(CO+'U8h_cmp.npz')['target'];r,o0=fit(gram(LAW+f'U{w}'));u,o1=fit(gram(LAW+f'U{w}u'));z=np.load(CO+f'U{w}u_cmp.npz');bu,cu=z['bh'].astype(float),z['ch'].astype(float);want=(1+t[...,0])/np.maximum(1+u[...,0],1e-3)-1;x=np.minimum(want,0)
    b=(1+bu)*(1+t[...,1])/np.maximum(1+u[...,1],.2)/(1+np.maximum(x,-.9))-1;c=(1+cu)*(1+t[...,2])/np.maximum(1+u[...,2],.2)-1
    why=np.full((24,32),'',object);s=lambda m,q:why.__setitem__(m&(why==''),q);s(WL>=w,'last width');s(~(o0&o1),'singular fit');s((r[...,:2]<-.5).any(-1),'plain codec loses over half');s(want>.01,'would have to add content');s((b<=-.5)|(b>=3)|(c<=-.5)|(c>=3)|(x<-.5),'constant at a bound')
    return dict(x=x,b=np.clip(b,-.5,3),c=np.clip(c,-.5,3),why=why,target=t,lawu=u,raw=r,kap={6:127.,4:.5}[w],tau=float(z['tau']),plain=(bu,cu))
def arms():
    A={}
    for w in WID:
        q=make(w);n=np.zeros((24,32));A[w,'g']=np.stack([n,q['b'],q['c'],q['x'],n+.5],-1);A[w,'h']=np.stack([n,q['b'],q['c'],q['x'],n+127],-1)
    return A,WL
def write(w,q,name):
    f=CO+name+'_cmp.npz';use=q['why']=='';d=dict(ah=np.zeros((24,32)),bh=np.where(use,q['b'],q['plain'][0]),ch=np.where(use,q['c'],q['plain'][1]),x=np.where(use,q['x'],0),use=use,kap=q['kap'],tau=q['tau'],plan=f'U{w}',target=q['target'],why=q['why'].astype(str))
    if os.path.exists(f): o=np.load(f);assert all(np.array_equal(o[k],d[k]) for k in('bh','ch','x','use')),(f,'is there with other values: not overwritten')
    else: np.savez(f,**d)
    return d
def const():
    U={}
    for w in WID:
        q=make(w);d=write(w,q,f'U{w}h');u=d['use'];U[w]=u.ravel().astype(int).tolist();m=WL<w;no=[(int(j),int(h),int(WL[j,h]),q['why'][j,h]) for j,h in np.argwhere(m&~u)]
        print(f'U{w}h: serves {int(u.sum())} of {int(m.sum())} heads whose last width is below {w}; loss x 5 50 95 {np.percentile(d["x"][u],(5,50,95)).round(4).tolist()}, bh {np.percentile(d["bh"][u],(5,50,95)).round(3).tolist()}, ch {np.percentile(d["ch"][u],(5,50,95)).round(3).tolist()}')
        print(f'   not served, stay at the width above (layer, head, last width, why): {no}')
    json.dump({**{str(w):U[w] for w in WID}},open(HERE+'/use159b.json','w'))
    np.savez(HERE+'/ref159b.npz',hx=fit(gram(HERE+'/../../E-0191/calls/law_out/HX1017_u2'))[0],**{f'plain{w}':fit(gram(LAW+f'U{w}u'))[0] for w in WID})      # laws on file the verdict needs where the runs are
    b=lambda v:np.where(v==2,7488,2048*v+2624);full=np.full((24,32),8);a=[14598240]
    for w in WID: full=np.where(np.array(U[w]).reshape(24,32)==1,w,full);a.append(int(b(full).sum()+96))
    print('bytes of the state, all heads at 8 / as many as may at 6 / at 4 / last:',a,int(b(WL).sum()+96))
def spec():
    old=json.load(open(R+'s153lA2ru.json'))['rows'];fitr=json.load(open(R+'s142lh.json'))['rows'] if os.path.exists(R+'s142lh.json') else None;assert len(old)==48 and all(x['meta']['gate']==0 for x in old)
    for n,p,c,res in(('s159lU6','U6','U6h','X'),('s159lU4','U4','U4h','X'),('s159lh','HX1017','HX1017_u2','NONE')):
        for tag,rows in(('v',old),('',fitr)):
            if rows: json.dump(dict(plan=p,cmp=c,rows=[dict(x,meta=dict(x['meta'],res=res,gate=0)) for x in rows]),open(R+n+tag+'.json','w'));print(n+tag,p,c,len(rows),'rows')
LIM=dict(a=.25,b=.03,c=.03)
def law(v='v',m='h'):
    """over the served heads: a: summed |difference| to the last plan's law over that of the same width without loss (U{w}u), limit .25 (step 142); b, c: mean absolute and signed mean difference <= .03 (step 153)"""
    H=gram(E+'s159lh'+v);h=fit(H)[0];B=np.load(HERE+'/ref159b.npz');h0=B['hx'];bad=0
    for w in WID:
        z=np.load(CO+f'U{w}{m}_cmp.npz');use=z['use'];G=gram(E+f's159lU{w}'+('' if m=='h' else m)+v);l=fit(G)[0];p=B[f'plain{w}'];d=(l-h)[use];q=np.abs(d).mean(0);s=d.mean(0);ra=np.abs(d[:,0]).sum()/np.abs((p-h)[use][:,0]).sum();ok=ra<=.25 and (q[1:]<=.03).all() and (np.abs(s[1:])<=.03).all();bad+=not ok
        print(f'U{w}{m}, {int(use.sum())} heads: mean absolute a b c {q.round(4).tolist()}, signed {s.round(4).tolist()}, median absolute {np.median(np.abs(d),0).round(5).tolist()}; a: {ra:.3f} of the distance without loss (limit .25), b c limit .03 {"PASS" if ok else "FAIL"}')
        n=np.abs((h-h0)[use]);print(f'   noise of the reference itself, last plan on these against the older 16 texts: mean absolute {n.mean(0).round(4).tolist()}')
        g=G.sum(0)[use];e=np.einsum('ni,nij,nj->n',d,g[:,:3,:3],d);we=np.einsum('ni,nij,nj->n',np.ones((len(d),2)),g[:,1:3,1:3],np.ones((len(d),2)));o=np.argsort(-np.abs(d[:,1:]).max(1))[:8];hd=np.argwhere(use);far=np.abs(d[:,1:]).max(1)>.1
        print('   worst heads by b, c (layer, head, last width | a b c | share of all squared discrepancy | share of all write energy):',[(int(hd[i][0]),int(hd[i][1]),int(WL[tuple(hd[i])]),d[i].round(3).tolist(),float(f'{e[i]/e.sum():.2e}'),float(f'{we[i]/we.sum():.2e}')) for i in o])
        o=np.argsort(-e)[:5];print(f'   heads further than .1 in b or c: {int(far.sum())}, with {we[far].sum()/we.sum():.2%} of the write energy and {e[far].sum()/e.sum():.2%} of the discrepancy; without them mean absolute b c {np.abs(d[~far][:,1:]).mean(0).round(4).tolist()}; largest shares of the discrepancy:',[(int(hd[i][0]),int(hd[i][1]),round(float(e[i]/e.sum()),3)) for i in o],f'; discrepancy / write energy over all heads {e.sum()/we.sum():.4f}')
    print('S159B LAW','FAIL' if bad else 'PASS');sys.exit(int(bad))
def refit():
    """one step in log gain on the law measured on the fit texts (s159lU6, s159lU4), response 1, changes shrunk by their jackknife error"""
    for w in WID:
        q=make(w);z=np.load(CO+f'U{w}h_cmp.npz');G=gram(E+f's159lU{w}');l=fit(G)[0];n=len(G);J=np.stack([fit(np.delete(G,t,0))[0] for t in range(n)]);t=z['target'];lg=lambda v:np.log(np.maximum(1+v,.2));o={}
        for i,k in((1,'b'),(2,'c')): D=lg(l[...,i])-lg(t[...,i]);v=(n-1)/n*((lg(J[...,i])-lg(J[...,i]).mean(0))**2).sum(0);o[k]=np.clip(np.exp(np.log1p(z[k+'h'])-D*np.maximum(0,1-v/np.maximum(D*D,1e-30)))-1,-.5,3)
        q.update(b=o['b'],c=o['c'],x=np.minimum(0,(1+z['x'])*(1+t[...,0])/np.maximum(1+l[...,0],.05)-1));q['why']=np.where(z['use'],'','x');d=write(w,q,f'U{w}h2');print(f'U{w}h2 written; change of bh, ch 5 50 95',[np.percentile((d[k]-z[k])[z['use']],(5,50,95)).round(4).tolist() for k in('bh','ch')])
        for tag in('v',''): s=json.load(open(R+f's159lU{w}{tag}.json'));json.dump(dict(s,cmp=f'U{w}h2'),open(R+f's159lU{w}h2{tag}.json','w'))
if __name__=='__main__':
    c_,*v=sys.argv[1:]
    if c_=='arms': A,W=arms();np.savez(A_+'E-0194/rep159b_in2.npz',W=W,**{f'{a}{w}':q for (w,a),q in A.items()})
    else: dict(const=const,spec=spec,law=law,refit=refit)[c_](*v)
