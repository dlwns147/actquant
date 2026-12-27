"""con164m.py (host, numpy): step 164 M, constants with which 6 and 4 bit hold the law of OUR last widths A2 (plan A2 + constants A2), as con159b.py does it for HX1017. con159b.py is imported, not edited
  NO NEW MEASUREMENT IS NEEDED FOR THE FIT: the plans U6, U4 are the same (one width in all heads), only the law to be met differs. For ALL 768 heads the laws of U6 and U4 were measured on the 16 fit texts with known constants (s159lU6, s159lU4: x, bh, ch of U{w}h; plain constants and no loss where that head did not serve in step 159B). One secant step in log gain from there to A2's law, response 1:
      x' = min(0, (1 + x) (1 + a*) / (1 + a) - 1)      1 + bh' = (1 + bh) (1 + b*) / (1 + b) x (1 + x) / (1 + x')      1 + ch' = (1 + ch) (1 + c*) / (1 + c)      target a* b* c* = 'target' of U8a_cmp.npz (measured law of A2, the first stage's target too)
      changes shrunk by their jackknife error, as con159b.refit
  SERVED: A2's last width below w, and the reasons of con159b.py: plain codec keeps at least half, no singular fit, no content to be added (> .01), constants inside their bounds
  The extra loss A2F (first and last store, until </think>) is NOT in these constants: the driver (joint164m.py) applies it in the middle stores too, on top of x
  const   U6a_cmp.npz, U4a_cmp.npz (E-0191/out/coef), use164m.json, ref164m.npz        spec    s164lU6v, s164lU4v, s164lAv: law of the two and of A2 + A2 without loss, 16 texts that no constant was fitted on (those of s159l*v)
  law     verdict, limits of step 159B unchanged: a .25 of the distance without loss; b, c mean absolute and signed <= .03"""
import os,sys,json,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE)
import con159b as B
CO,LAW,R,E,fit,gram,WID=B.CO,B.LAW,B.R,B.E,B.fit,B.gram,(6,4);WL=np.array(json.load(open(HERE+'/wid161.json'))['A2']).reshape(24,32)
def make(w):
    t=np.load(CO+'U8a_cmp.npz')['target'];z=np.load(CO+f'U{w}h_cmp.npz');G=gram(E+f's159lU{w}');l,ok=fit(G);n=len(G);J=np.stack([fit(np.delete(G,i,0))[0] for i in range(n)]);r=fit(gram(LAW+f'U{w}'))[0];lg=lambda v:np.log(np.maximum(1+v,.2));o={}
    want=(1+z['x'])*(1+t[...,0])/np.maximum(1+l[...,0],1e-3)-1;x=np.minimum(want,0)
    for i,k in((1,'b'),(2,'c')): D=lg(l[...,i])-lg(t[...,i]);v=(n-1)/n*((lg(J[...,i])-lg(J[...,i]).mean(0))**2).sum(0);o[k]=np.exp(np.log1p(z[k+'h'])-D*np.maximum(0,1-v/np.maximum(D*D,1e-30)))*((1+z['x'])/(1+np.maximum(x,-.9)) if k=='b' else 1)-1
    why=np.full((24,32),'',object);s=lambda m,q:why.__setitem__(m&(why==''),q);s(WL>=w,'last width');s(~ok,'singular fit');s((r[...,:2]<-.5).any(-1),'plain codec loses over half');s(want>.01,'would have to add content');b,c=o['b'],o['c'];s((b<=-.5)|(b>=3)|(c<=-.5)|(c>=3)|(x<-.5),'constant at a bound')
    return dict(x=x,b=np.clip(b,-.5,3),c=np.clip(c,-.5,3),why=why,target=t,kap={6:127.,4:.5}[w],tau=float(z['tau']),law=l,old=z)
def const():
    U={};bt=lambda v:np.where(v==2,7488,2048*v+2624);full=np.full((24,32),8);a=[14598240]
    for w in WID:
        q=make(w);use=q['why']=='';f=CO+f'U{w}a_cmp.npz';z=q['old'];d=dict(ah=np.zeros((24,32)),bh=np.where(use,q['b'],z['bh']),ch=np.where(use,q['c'],z['ch']),x=np.where(use,q['x'],0),use=use,kap=q['kap'],tau=q['tau'],plan=f'U{w}',target=q['target'],why=q['why'].astype(str))
        if os.path.exists(f): o=np.load(f);assert all(np.array_equal(o[k],d[k]) for k in('bh','ch','x','use')),(f,'is there with other values: not overwritten')
        else: np.savez(f,**d)
        U[w]=use.ravel().astype(int).tolist();m=WL<w;P=lambda v:np.percentile(v,(5,50,95)).round(3).tolist();new=use&~z['use'];print(f"U{w}a serves {int(use.sum())} of {int(m.sum())} heads whose A2 width is below {w} ({int(new.sum())} of them did not serve HX1017); x 5 50 95 {P(d['x'][use])}, bh {P(d['bh'][use])}, ch {P(d['ch'][use])}; change against U{w}h, heads that served there: bh {P((d['bh']-z['bh'])[use&z['use']])}, ch {P((d['ch']-z['ch'])[use&z['use']])}")
        print('   not served (layer, head, A2 width, why):',[(int(j),int(h),int(WL[j,h]),q['why'][j,h]) for j,h in np.argwhere(m&~use)]);full=np.where(use,w,full);a.append(int(bt(full).sum()+96))
    json.dump({str(w):U[w] for w in WID},open(HERE+'/use164m.json','w'));np.savez(HERE+'/ref164m.npz',hx=np.load(CO+'U8a_cmp.npz')['target'],**{f'plain{w}':fit(gram(LAW+f'U{w}u'))[0] for w in WID});print('bytes of the state, all heads at 8 / as many as may at 6 / at 4 / A2:',a,int(bt(WL).sum()+96))
def spec():
    d=json.load(open(R+'s159lU6v.json'))['rows']
    for n,p,c,res in(('s164lU6v','U6','U6a','X'),('s164lU4v','U4','U4a','X'),('s164lAv','A2','A2','NONE')): json.dump(dict(plan=p,cmp=c,rows=[dict(x,meta=dict(x['meta'],res=res,gate=0)) for x in d]),open(R+n+'.json','w'));print(n,p,c,len(d),'rows')
def law():
    """con159b.law with the files and names of A2 (its text read at run time)"""
    import inspect;s=inspect.getsource(B.law)
    for a,b in(("E+'s159lh'+v","E+'s164lA'+v"),("'/ref159b.npz'","'/ref164m.npz'"),("f's159lU{w}'+('' if m=='h' else m)+v","f's164lU{w}'+v"),("S159B LAW","S164M LAW"),("the last plan's law","A2's law")): assert s.count(a)==1,a;s=s.replace(a,b)
    ns=dict(vars(B),WL=WL,HERE=HERE);exec(s,ns);ns['law']('v','a')
if __name__=='__main__': dict(const=const,spec=spec,law=law)[sys.argv[1]]()
