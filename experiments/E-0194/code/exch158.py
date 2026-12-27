"""exch158.py [--dir B] [--price F] [--bytime] (host, numpy only): step 157b, THE FROZEN TEST on the 16 test texts, which price159.py never reads. Prices come from the 16 fit texts (F = price159.npz)
EXCHANGES (equal bytes, one event, the rest of the text measured; .3 to 3.4 % apart in bytes, so both sides are taken per freed byte):
  E1  state group g  or  4 > 3 of a pair of blocks (32 a text)      E2  with that pair already at 3 bit: state group g  or  its second cut 3 > 2 (8 a text; whole rows b@3 + g and b@2, no sum of units in the measurement)
  measured = sum over tokens after the event of S(s) KL(R || row) / bytes, marginal over b@3 in E2; an exchange (time, kind, group, age) = mean over its test texts of state - KV; its sign is what a score has to give
AMENDED 12-27 17:29, before any f158 output (partner p84); the pooled reading above stands beside it:
  RIVAL 'horizon isolated' = the same curves and KV age interpolation, one fixed delay distribution in place of the text left (price159.Price fixed=True). THE HORIZON IS EARNED only if price minus this rival has its interval above 0
  PER TEXT: unit = text; share right = 1/2 of the text's E1 share + 1/2 of its E2 share; paired differences, texts drawn inside each event time. Same rule as the pooled one (70 %, lower end above 50 %, no horizon). Reversals: mean measured state - KV of a text's own reversals, mean over the texts that have any, E1 and E2 weighted 1/2 each
  The 16 texts are withheld FORK measurements, not unseen texts (they helped to build the step 103 prices that shaped the groups)
SCORES  price: C of price158 (delay curves, plain sum) at the text's own prompt and event | signed: the same from the signed second moments of the fit texts at that event time, cross terms kept | no horizon: one fixed number a unit (Price.free) | STATE LAST: the KV cut is always the cheaper one
READING, as amended 12-27 18:02 before any fork output was read: PASS if the price orders >= 70 % of all exchanges right, with the lower end of its 95 % interval above 50 %, AND beats 'no horizon' with the interval of the difference above 0 (10,000 draws of the test texts, inside each event time). STATE LAST is no gate any more: the lead over it has its own line and decides what is CLAIMED. E1 and E2 beside it.
 REVERSALS = exchanges where the price sends the state group down BEFORE the KV cut (STATE LAST is wrong there if they are real): HOLD if the mean measured state - KV over them is below 0 with its interval; that decides what is claimed about interleaving. Told apart for E2 (before 3 > 2) and E1 (before 4 > 3)
 ADDITIVITY: b@3 + g over (b@3) + (g) in the same text, plain; and with the signed cross term of that text. If the price misses and signed passes, the form is the signed one, not the plain sum
  whole [--price F] [--dir B]   the plain sum of units over a whole schedule against 157a's measured damage of JK, JL, JS on the 32 texts (j157_*.r157.npz)
  test DIR                      synthetic records with known prices: noiseless -> the price is right (nearly) everywhere; prices with cheap state -> reversals hold; state dear everywhere -> none"""
import os,sys,glob,json,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE)
import forks158 as F,price159 as PR
D3,D2=F.HB[4]-F.HB[3],F.HB[3]-F.HB[2];NM=('price','signed','no horizon','STATE LAST','horizon isolated')
def table(B,f,bytime=False):
    """one line an exchange and text: [text, time, kind, group, age, measured state - KV per MB, 4 scores' state - KV]"""
    z=np.load(f);P=PR.prices(z);G=z['gram_t'];T=PR.load(B,'test');S=PR.surv(H=8192,scale=12288);O=[];AD=[]
    assert len(T)==16
    for i,(_,h,n,p,a,w) in enumerate(T):
        A=PR.Price(P,p,S,bytime);J=PR.Price(P,p,S,bytime,True);ji=J.state(n)/J.B*1e6;jk=lambda b:J.kvd(n,a[f'b{b}w3'][0]['age'])@J.W(n)*2/np.array([2*D3,2*D2])*1e6;fs,fk=A.free();cs=A.state(n)/A.B*1e6;d={k:(v[1]*w).sum() for k,v in a.items()};Q=G[h]*w.sum()
        for k,(q,_,x) in a.items():
            g,b=q['g'],q['b']
            if g is None: continue
            gn=f'g{g:02d}';kv=lambda b:A.kvd(n,a[f'b{b}w3'][0]['age'])@A.W(n)*2/np.array([2*D3,2*D2])*1e6
            if b is None:
                for b in range(F.NAGE): O.append((i,h,0,g,b,1e6*(d[gn]/A.B[g]-d[f'b{b}w3']/(2*D3)),cs[g]-kv(b)[0],1e6*(Q[g,g]/A.B[g]-Q[15+b,15+b]/(2*D3)),fs[g]-fk[0,b],1.,ji[g]-jk(b)[0]))
            else:
                O.append((i,h,1,g,b,1e6*((d[k]-d[f'b{b}w3'])/A.B[g]-(d[f'b{b}w2']-d[f'b{b}w3'])/(2*D2)),cs[g]-kv(b)[1],1e6*((Q[g,g]+2*Q[g,15+b])/A.B[g]-(Q[19+b,19+b]+2*Q[19+b,15+b])/(2*D2)),fs[g]-fk[1,b],1.,ji[g]-jk(b)[1]))
                xb,xg=a[f'b{b}w3'][2],a[gn][2];AD.append((i,d[k],d[gn]+d[f'b{b}w3'],(w*xb*xg).sum()*float(z['kappa'])))
    return np.array(O),np.array(AD)
def shares(O,nb,seed=158):
    """-> per draw [scores, (all, E1, E2)] share right, [E1, E2, all] mean of the reversals; draw 0 = the texts themselves"""
    h=np.array([O[O[:,0]==i,1][0] for i in range(16)]);r=np.random.default_rng(seed);W=np.zeros((nb+1,16));W[0]=1
    for t in(0,1): q=np.nonzero(h==t)[0];c=r.multinomial(len(q),np.ones(len(q))/len(q),nb);W[1:,q]=c
    key=O[:,1]*1000+O[:,2]*500+O[:,3]*10+O[:,4];u,j=np.unique(key,return_inverse=True);M=np.zeros((len(u),16));V=np.zeros((len(u),16,6));M[j,O[:,0].astype(int)]=1;V[j,O[:,0].astype(int)]=O[:,5:11];n=W@M.T;v=np.einsum('dt,ctk->dck',W,V)/np.maximum(n,1)[:,:,None];ok=n>0;kind=(u%1000)//500
    m=v[:,:,0];right=(v[:,:,1:]>0)==(m>0)[:,:,None];sel=[np.ones(len(u),bool),kind==0,kind==1];sh=np.stack([(right*(ok&s)[:,:,None]).sum(1)/np.maximum((ok&s).sum(1),1)[:,None] for s in sel],2);rev=v[:,:,1]<0
    f=lambda s:np.where((rev&ok&s).sum(1)>0,(m*(rev&ok&s)).sum(1)/np.maximum((rev&ok&s).sum(1),1),np.nan);g=lambda s:((m<0)&rev&ok&s).sum(1)/np.maximum((rev&ok&s).sum(1),1);return sh,np.stack([f(s) for s in sel],1),np.stack([g(s) for s in sel],1),[(rev[0]&s).sum() for s in sel],[int(s.sum()) for s in sel],((m[0]<0)&sel[0]).sum(),((v[0,:,1]>0)!=(v[0,:,3]>0),right[0])
def pertext(O,nb,seed=159):
    """-> per draw: share right [score] and [score, kind]; reversals (E1, E2, half and half); how many texts have reversals of each kind"""
    s=np.full((16,5,2),np.nan);v=np.full((16,2),np.nan);h=np.zeros(16)
    for i in range(16):
        for k in(0,1): q=O[(O[:,0]==i)&(O[:,2]==k)];h[i]=q[0,1];s[i,:,k]=((q[:,6:11]>0)==(q[:,5:6]>0)).mean(0);r=q[:,6]<0;v[i,k]=q[r,5].mean() if r.any() else np.nan
    r=np.random.default_rng(seed);W=np.zeros((nb+1,16));W[0]=1
    for t in(0,1): q=np.nonzero(h==t)[0];W[1:,q]=r.multinomial(len(q),np.ones(len(q))/len(q),nb)
    a=np.einsum('dt,tsk->dsk',W,s)/16;m=np.isfinite(v);c=W@m
    with np.errstate(invalid='ignore',divide='ignore'): R=np.where(c>0,(W@np.where(m,v,0))/c,np.nan)
    return a.mean(2),a,np.column_stack([R,R.mean(1)]),m.sum(0)
def read(B,f,bytime=False,nb=10000,quiet=False):
    O,AD=table(B,f,bytime);sh,rm,rs,nr,nu,true,(dis,rt)=shares(O,nb);ci=lambda v:np.nanpercentile(v,(2.5,97.5)) if np.isfinite(v).any() else (np.nan,np.nan);say=(lambda *a:None) if quiet else print;K=('all','E1: state or 4 > 3','E2: state or 3 > 2 given the first')
    say(f'{len(O)} measured exchanges on 16 test texts = {nu[0]} different ones ({nu[1]} E1, {nu[2]} E2); the state group is really the cheaper side in {true}')
    for k in range(3): say(f'  {K[k]}: share right '+' | '.join(f'{NM[s]} {100*sh[0,s,k]:.0f} % [{100*ci(sh[1:,s,k])[0]:.0f}, {100*ci(sh[1:,s,k])[1]:.0f}]' for s in range(5)))
    d={s:(sh[0,0,0]-sh[0,s,0],*ci(sh[1:,0,0]-sh[1:,s,0])) for s in(1,2,3,4)};say('  price minus: '+' | '.join(f'{NM[s]} {100*v[0]:+.0f} [{100*v[1]:+.0f}, {100*v[2]:+.0f}] points' for s,v in d.items()))
    say(f'  where price and no horizon disagree (the only exchanges that can tell them apart): {dis.sum()} of {len(dis)}; the price is right in {rt[dis,0].sum()} of them')
    ok=sh[0,0,0]>=.7 and ci(sh[1:,0,0])[0]>.5 and d[2][1]>0;rv={}
    for k in(2,1,0): l,u=ci(rm[1:,k]);rv[k]=nr[k]>0 and u<0;say(f'  REVERSALS by the price, {K[k]}: {nr[k]} exchanges; '+(f'state really cheaper in {100*rs[0,k]:.0f} %; measured state - KV {rm[0,k]:+.3f} [{l:+.3f}, {u:+.3f}] nats a text and MB: {"HOLD" if rv[k] else "NOT SHOWN"}' if nr[k] else 'none'))
    pt,pk,pr,nt=pertext(O,nb);say('  PER TEXT (amended), half E1 and half E2: share right '+' | '.join(f'{NM[s]} {100*pt[0,s]:.0f} % [{100*ci(pt[1:,s])[0]:.0f}, {100*ci(pt[1:,s])[1]:.0f}] (E1 {100*pk[0,s,0]:.0f}, E2 {100*pk[0,s,1]:.0f})' for s in range(5)))
    e={s:(pt[0,0]-pt[0,s],*ci(pt[1:,0]-pt[1:,s])) for s in(1,2,3,4)};say('    price minus, paired by text: '+' | '.join(f'{NM[s]} {100*v[0]:+.0f} [{100*v[1]:+.0f}, {100*v[2]:+.0f}] points' for s,v in e.items()));okt=pt[0,0]>=.7 and ci(pt[1:,0])[0]>.5 and e[2][1]>0;rt_={}
    for k in(1,0,2): l,u=ci(pr[1:,k]);rt_[k]=bool(np.isfinite(pr[0,k]) and u<0);say(f"    reversals per text, {('E1','E2','half and half')[k]}"+(f' ({nt[k]} texts have any)' if k<2 else '')+(f': measured state - KV {pr[0,k]:+.3f} [{l:+.3f}, {u:+.3f}]: {"HOLD" if rt_[k] else "NOT SHOWN"}' if np.isfinite(pr[0,k]) else ': none'))
    hz=(d[4][1]>0,e[4][1]>0);r=lambda c:AD[:,1].sum()/c.sum();g=np.random.default_rng(1).integers(0,16,(2000,16));I=[np.nonzero(AD[:,0]==i)[0] for i in range(16)]
    for nm,c in(('plain',AD[:,2]),('with the signed cross term of the text itself',AD[:,2]+AD[:,3])): q=[AD[j,1].sum()/c[j].sum() for j in(np.concatenate([I[i] for i in x]) for x in g)];say(f'  ADDITIVITY, both lowered over the sum of each, {nm}: {r(c):.3f} [{ci(q)[0]:.3f}, {ci(q)[1]:.3f}]')
    say('READING, pooled:','PASS, the price orders exchanges' if ok else 'NOT PASSED','| reversals before the second cut',('HOLD' if rv[2] else 'not shown'))
    say('READING, per text:','PASS' if okt else 'NOT PASSED','| reversals before the second cut','HOLD' if rt_[1] else 'not shown','\nHORIZON EARNED over the isolated score: pooled',hz[0],', per text',hz[1],'\nLEAD OVER STATE LAST, outside the verdict (decides the claim only), points: pooled',f'{100*d[3][0]:+.0f} [{100*d[3][1]:+.0f}, {100*d[3][2]:+.0f}]',', per text',f'{100*e[3][0]:+.0f} [{100*e[3][1]:+.0f}, {100*e[3][2]:+.0f}]','; E2 reversals hold in both:',bool(rv[2] and rt_[1]),'\nBOTH READINGS:','PASS' if ok and okt else 'NOT both');return ok,sh[0],rv,nr,true,dict(okt=okt,pt=pt[0],hz=hz,rt=rt_,e=e)
def whole(B,f,bytime=False):
    import solve158 as Q
    z=np.load(f);P=PR.prices(z);S=PR.surv(H=8192,scale=12288);o={}
    for s in sorted(glob.glob(F.R+'j157_[0-3].json')):
        X=json.load(open(s))['rows'];y=np.load(os.path.join(B,os.path.basename(s)[:-5]+'.jsonl.r157.npz'))
        for i,x in enumerate(X):
            a=x['meta']['arm']
            if a not in('JK','JL','JS'): continue
            p=len(x['prompt_ids']);n=x['n_end'];c=Q.Case(PR.Price(P,p,S,bytime),p,8192,x['meta']['M']);t=Q.queue(c,Q.ranked(dict(JK=[4,'all',3],JL=[4,3,'all'],JS=['all',4,3])[a]));w=S[:n];o.setdefault(a,[]).append(((y['kl'][i,p-1:p-1+n]*w).sum()/w.sum(),c.cost(t)/w.sum(),*(v/w.sum() for v in c.cost(t,True))))
    print('damage x 1,000 a token, weighted by S: measured whole schedule | plain sum of units (state, first cuts, second cuts) | measured / sum')
    for a,v in o.items(): v=1e3*np.array(v).mean(0);print(f'  {a} {v[0]:.3f} | {v[1]:.3f} ({v[2]:.3f}, {v[3]:.3f}, {v[4]:.3f}) | {v[0]/v[1]:.2f}')
def test(B):
    keep=PR.truth
    def run(nm,scale,noise,seed,slow=False,age=False):
        def tr(s=0):
            if age: fs,fk,a,t=keep(s);g_=np.exp(np.linspace(-9,-6.2,15));return (lambda n,g,u:g_[g]+0*np.asarray(u)),(lambda n,c,b,u:np.exp(-7.6)*(1.,1.3)[c]*(((128,384,656,912) if n<3000 else (128,1408,2720,4000))[b]/900.)**.8+0*np.asarray(u)),a,t      # nothing depends on the delay: only the KV's age moves the order
            fs,fk,a,t=keep(s);sl=lambda n,g,u:scale*np.exp(-7.5)*(.3+.05*g)*(np.asarray(u)/1000.)**1.5      # slow: damage of the state only builds up, so early it is dear and late it is cheap
            return (sl if slow else lambda n,g,u:scale*fs(n,g,u)),fk,a,t
        PR.truth=tr;d=os.path.join(B,nm);PR.synth(d,seed,noise);PR.fit(d,d+'/price.npz',nb=2,quiet=True);print(f'--- {nm}: state prices x {scale}, text noise {noise}');return read(d,d+'/price.npz',nb=2000)
    ok,sh,rv,nr,true,x=run('plain',.6,.0,3);assert sh[0,0]>.9 and rv[2] and nr[0]>10 and sh[3,0]<.5      # the order hardly changes with the horizon here: 'no horizon' is as good and must not be beaten
    ok,sh,rv,nr,true,x=run('crossing',1.,.0,3,True);assert ok and sh[0,0]>.9 and sh[0,0]-sh[2,0]>.1 and x['okt'] and x['hz']==(True,True)
    ok,sh,rv,nr,true,x=run('age',1.,.0,3,age=True);assert x['hz']==(False,False) and abs(x['pt'][0]-x['pt'][4])<.02 and x['pt'][0]>.9      # what the age model wins is not credited to the horizon
    run('noisy',.6,.6,4)
    ok,sh,rv,nr,true,x=run('dear',60.,.0,3);assert nr[0]==0 and true==0 and sh[3,0]==1 and not ok
    ok,sh,rv,nr,true,x=run('free',.001,.0,3);assert true==nr[0]==240 and rv[2] and sh[3,0]==0
    PR.truth=keep;print('exch158 TEST PASS')
if __name__=='__main__':
    v=sys.argv[1:];g=lambda k,d:v[v.index(k)+1] if k in v else d;B,f=g('--dir',PR.D+'b/'),g('--price',PR.OUT)
    if v[:1]==['test']: test(v[1])
    elif v[:1]==['whole']: whole(B,f,'--bytime' in v)
    else: read(B,f,'--bytime' in v)
