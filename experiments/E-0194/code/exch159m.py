"""exch159m.py [--dir B] [--price F] (host, numpy only): step 159 M, THE FROZEN TEST of the middle widths on the 16 withheld texts. Prices come from the 16 fit texts (price159m.npz)
EXCHANGE   A = ONE group g 8 > last (8 rows of the text in f158) against B = TWO OR THREE groups to 6 or 4 bit in one event (12 rows of the text in f163m), about the same bytes (exch163m.json, drawn before any output of a middle width). 96 a text, 1,536 in all. g may itself be in B: then the question is 'last width, or stop earlier and take another group along'
  measured x = [sum of S KL(A)] / bytes(A) - [sum of S KL(B)] / bytes(B), nats a text and MB, over the same tokens (both rows cut at the end of the shorter), whole rows, nothing added up in the measurement; x > 0: B, the middle widths, is the cheaper way to free the bytes
MATCHED    the same rows B against THEIR OWN groups at 8 > last in the same text: y = [sum over the groups of B of (bytes at 6 or 4 / bytes at last) x KL(8 > last)  -  KL(B)] / bytes(B), weighted by S as above. Same groups, same bytes; only the width differs: y > 0 = stopping at a middle width costs less than its share of the whole
           lowering. (x mixes that with which groups are cheap: a cheap pair at bad middle widths would still win over a dear group.) KL(B) holds two or three groups lowered together, the other side is a sum of single rows: 157b's sub-additivity (.70) helps B, so y is also told against .70 of the sum = V1s
SCORES     price: C of price159m (delay curves of the fit texts, weights = text still to come on those tokens; steps and groups added) | widths ignored: the old price of 8 > last times the share of bytes | no horizon: the fixed number a unit | ALWAYS SPREAD: B cheaper every time | ALWAYS ONE: A cheaper every time
UNIT = text; share right of a text over its 96 exchanges; 10,000 draws of the texts inside each event time, 95 % intervals
RULE, frozen before any output of f163m:
  V1 MIDDLE WIDTHS HOLD       mean y over the 12 rows of a text, mean over the texts, has its interval above 0 against the plain sum AND against .70 of the sum (V1s). Only the first: 'cheaper by the plain sum, not told apart from sub-additivity'
  V2 PRICE ORDERS THEM        price right on >= 70 % of the exchanges, lower end above 50 %, AND price minus the better of the two constant rules has its interval above 0. Not passed because a constant rule is as good: said so
  V3 SIZE                     sum of measured y over sum of predicted y, with interval. The forecast gain of solve159m.py is called CREDIBLE only if the whole interval lies in 1/2 to 2
  Outside the verdict: price minus widths ignored (do the step prices tell anything the old ones did not) and minus no horizon (157b: not earned); the same without the exchanges in which g is in B; by stage of B
  WHAT FOLLOWS   V1 not shown: no main run with middle widths. V1 holds: the main run on N8 with the plan of solve159m.py, whatever V2 says; V2 decides the words
  freeze   writes ../exch159m_rule.txt: this rule, sha of this file, of price159m.py, forks159m.py, exch163m.json and of the 16 specs; again after a change of constants: added below; refuses once an output of f163m is on file          test DIR   known prices"""
import os,sys,json,glob,hashlib,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE)
import forks158 as F,price159 as PR,price159m as PM,forks159m as FM
NM=('price','widths ignored','no horizon','always spread','always one');SUB=.70
def table(B,f):
    """exchanges [text, time, g, g in B, has a 4-bit group, x per MB, price x, widths-ignored x, no-horizon x]; rows B [text, y, y against SUB of the sum, predicted y, 4-bit group]"""
    P=PM.prices(np.load(f));S=PR.surv(H=8192,scale=12288);O=[];Y=[];A_=FM.stage_bytes();ix={6:0,4:1}
    for i,(t,o) in enumerate(PM.pair(PM.load(B,'test'),PR.load(B,'test'))):
        _,h,n,p,b,_,w=t;m=len(w);assert w.shape==next(iter(b.values())).shape;A=PM.Price(P,p,S[:n-p+1+m]);st=A.steps(n);fr=A.freestep();cs=np.cumsum(st,0);cf=np.cumsum(fr*A.Bs,0);one={k:v[1][:m] for k,v in o[4].items() if v[0]['b'] is None};assert len(one)==8 and len(b)==FM.NB
        for q,z in b.items():
            fb=sum(A_[ix[s],j] for j,s in q);u=sum(A_[ix[s],j]/A.B[j]*(one[f'g{j:02d}']*w).sum() for j,s in q);v=(z*w).sum();Y.append((i,1e6*(u-v)/fb,1e6*(SUB*u-v)/fb,1e6*sum(A_[ix[s],j]/A.B[j]*cs[2,j]-cs[ix[s],j] for j,s in q)/fb,any(s==4 for _,s in q)))
        for a,k in one.items():
            g=int(a[1:])
            for q,z in b.items():
                fb=sum(A_[ix[s],j] for j,s in q);O.append((i,h,g,any(j==g for j,_ in q),any(s==4 for _,s in q),1e6*((k*w).sum()/A.B[g]-(z*w).sum()/fb),1e6*(cs[2,g]/A.B[g]-sum(cs[ix[s],j] for j,s in q)/fb),1e6*(cs[2,g]/A.B[g]-sum(A_[ix[s],j]/A.B[j]*cs[2,j] for j,s in q)/fb),1e6*(cf[2,g]/A.B[g]-sum(cf[ix[s],j] for j,s in q)/fb)))
    O=np.array(O,float);assert len(O)==16*8*FM.NB;return O,np.array(Y,float)
def read(B,f,nb=10000,quiet=False):
    O,Y=table(B,f);say=(lambda *a:None) if quiet else print;h=np.array([O[O[:,0]==i,1][0] for i in range(16)]);r=np.random.default_rng(163);W=np.zeros((nb+1,16));W[0]=1
    for t in(0,1): q=np.nonzero(h==t)[0];W[1:,q]=r.multinomial(len(q),np.ones(len(q))/len(q),nb)
    ci=lambda v:np.nanpercentile(v[1:],(2.5,97.5));mean=lambda v:(lambda m:(W@np.where(m,v,0))/np.maximum(W@m,1e-9))(np.isfinite(v))
    def sh(O):
        s=np.full((16,5),np.nan)
        for i in range(16):
            o=O[O[:,0]==i]
            if len(o): y=o[:,5]>0;s[i]=[((o[:,6]>0)==y).mean(),((o[:,7]>0)==y).mean(),((o[:,8]>0)==y).mean(),y.mean(),1-y.mean()]
        return s
    p=lambda v,k=100,u=' %':f'{k*v[0]:.0f}{u} [{k*ci(v)[0]:.0f}, {k*ci(v)[1]:.0f}]';s=sh(O);M=[mean(s[:,j]) for j in range(5)];say(f'{len(O)} exchanges, 16 withheld texts: share right, per text: '+' | '.join(f'{NM[j]} {p(M[j])}' for j in range(5)))
    c=3 if M[3][0]>=M[4][0] else 4;d=M[0]-M[c];up=O[:,6]>0;y=np.array([Y[Y[:,0]==i,1:].mean(0) for i in range(16)]);y4=np.array([[Y[(Y[:,0]==i)&(Y[:,4]==k),1].mean() if ((Y[:,0]==i)&(Y[:,4]==k)).any() else np.nan for k in(0,1)] for i in range(16)]);y1,ys=W@y[:,0]/16,W@y[:,1]/16;R=(W@y[:,0])/(W@y[:,2]);q3=lambda v:f'{v[0]:+.3f} [{ci(v)[0]:+.3f}, {ci(v)[1]:+.3f}]'
    v1=(bool(ci(y1)[0]>0),bool(ci(ys)[0]>0));v2=bool(M[0][0]>=.7 and ci(M[0])[0]>.5 and ci(d)[0]>0);v3=bool(ci(R)[0]>=.5 and ci(R)[1]<=2 and y1[0]>0);X=mean(np.array([O[(O[:,0]==i)&up,5].mean() if ((O[:,0]==i)&up).any() else np.nan for i in range(16)]))
    say(f'  MATCHED, same groups and bytes, {len(Y)} rows: the middle width saves {q3(y1)} nats a text and MB against the plain sum, {q3(ys)} against {SUB} of it; to 6 bit only {q3(mean(y4[:,0]))}, with a 4-bit group {q3(mean(y4[:,1]))} (plain); predicted {y[:,2].mean():+.3f}')
    say(f'  the price sends the bytes to the middle widths in {up.sum()} of {len(O)} exchanges'+(f'; measured saving there {X[0]:+.3f} [{ci(X)[0]:+.3f}, {ci(X)[1]:+.3f}] nats a text and MB; the middle is really cheaper in {100*(O[up,5]>0).mean():.0f} %' if up.any() else ''));dn=~up
    if dn.any(): say(f'  where the price keeps the one group: {dn.sum()} exchanges, mean measured x {O[dn,5].mean():+.3f}, one group really cheaper in {100*(O[dn,5]<0).mean():.0f} %')
    say(f'  price minus {NM[c]} {p(d,u=" points")} | minus widths ignored {p(M[0]-M[1],u=" points")} | minus no horizon {p(M[0]-M[2],u=" points")}')
    for nm,q in(('without the exchanges in which g is in B',O[:,3]==0),('B at 6 bit only',O[:,4]==0),('B with a 4-bit group',O[:,4]==1)): t=sh(O[q]);say(f'  {nm}, {q.sum()}: '+' | '.join(f'{NM[j]} {p(mean(t[:,j]))}' for j in range(4))+f'; mean x {O[q,5].mean():+.3f}')
    say(f"READING  V1 middle widths {'HOLD' if all(v1) else 'cheaper by the plain sum, not told apart from sub-additivity' if v1[0] else 'NOT SHOWN'} | V2 price orders them: {'PASS' if v2 else 'NOT PASSED'+(' (a constant rule is as good)' if M[0][0]>=.7 and ci(M[0])[0]>.5 else '')} | V3 size, measured over predicted {R[0]:.2f} [{ci(R)[0]:.2f}, {ci(R)[1]:.2f}]: {'CREDIBLE' if v3 else 'NOT CREDIBLE as forecast'}");return v1,v2,v3,M,R
def rule():
    o=glob.glob(PR.D+'b/f163m_*');assert not o,('an output is on file already',o[:2]);h=lambda f:hashlib.sha256(open(f,'rb').read()).hexdigest()[:16];t=os.path.join(HERE,'..','exch159m_rule.txt');old=open(t).read()+'\n\nFROZEN AGAIN, still without any output of f163m (constants or specs changed); the block below holds\n' if os.path.exists(t) else ''
    q=[os.path.join(HERE,n) for n in('exch159m.py','price159m.py','forks159m.py','exch163m.json','price159.npz')]+sorted(glob.glob(F.R+'f163m_*.json'));assert len(q)==21;import time;open(t,'w').write(old+'FROZEN '+time.strftime('%Y-%m-%d %H:%M')+', before any output of f163m\n'+__doc__+'\n\nsha256, first 16\n'+'\n'.join(f'{h(f)}  {os.path.basename(f)}' for f in q)+'\n');print(open(t).read()[-1100:])
def test(B):
    o={}
    for nm,fr,seed in(('error',np.array([[.01],[.1]])*np.ones((2,15)),3),('mixed',np.array([[.05],[.25]])*np.ones((2,15)),3),('dear middle',np.array([[.9],[.95]])*np.ones((2,15)),4),('noisy',np.array([[.1],[.35]])*np.ones((2,15)),5)):
        d=os.path.join(B,nm.replace(' ','_'));PM.synth(d,seed,.5 if nm=='noisy' else .0,fr);PR.fit(d,d+'/price159.npz',nb=2,quiet=True);PM.fit(d,d+'/price159.npz',d+'/price159m.npz',nb=2,quiet=True);print('---',nm);o[nm]=read(d,d+'/price159m.npz',2000)
    assert all(o['error'][0]) and all(o['mixed'][0]) and o['noisy'][0][0] and o['noisy'][2] and all(o[k][3][0][0]>.9 for k in o) and all(o[k][1] for k in('error','mixed')) and not any(o['dear middle'][0]);print('exch159m TEST PASS')
if __name__=='__main__':
    v=sys.argv[1:];g=lambda k,d:v[v.index(k)+1] if k in v else d
    if v[:1]==['freeze']: rule()
    elif v[:1]==['test']: test(v[1])
    else: read(g('--dir',PR.D+'b/'),g('--price',PM.OUT))
