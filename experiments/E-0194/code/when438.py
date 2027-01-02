"""when438.py (host, files only; step 438, round i57; rules FROZEN 2027-01-02 16:25 before output): WHY does lowering KV one unit at a time keep +2.7 counter lines against the same 128 steps in two lots (step 399, Oa - On, Qwen, 100 texts)?
A EXPOSURE  damage grows with the tokens spent at freed bytes: f(t) = KV unit-steps taken by On less those taken by Oa at token t; H(t) = sum of f up to t (x 128 tokens), f and H from the two tables
B BURST     64 units at one token put a joint error in at once: fresh errors sit right after the lots
LINES       deficit d(i, line) = right in Oa - right in On; position of a line = mean of its places in the two texts, only lines both wrote with a place after the first lot
SLIPS       fresh errors: recall slips (left number not the arm's own last value), On - Oa, same lines: a slip does not carry on, a wrong line does
KILLS A     slope of d on H through 0 (texts resampled 20,000 x) has an interval holding 0, OR the 256 tokens after each lot hold at least twice their share of the lines in the slip excess, with the interval of (share of excess - share of lines) above 0 [Claude's rule; its second half read on slips, since a wrong line is carried on]
KILLS B     the slip excess outside those windows is above 0 and holds at least its share
both dead or neither: OPEN. Beside: slips on f, and the excess by thirds of the way between the lots"""
import json,re,numpy as np,tokenizers,mk318c as S,grade269 as G,mk179 as K9
T=tokenizers.Tokenizer.from_file(G.D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');NI,n=100,720;I=[S.gen(i) for i in range(NI)];W=np.random.default_rng(0).multinomial(NI,[1/NI]*NI,20000);LN=re.compile(r'^\s*(\d+)\.\s*([A-Z]):\s*(-?\d+)\s*([+-])\s*(\d+)\s*=\s*(-?\d+)\s*$')
def load(a):
    d=json.load(open(f'{K9.SP}/q179kr1{a}.json'))['rows'][0];p=len(d['prompt_ids']);u=[4]*64;g=np.zeros(40000)
    for t,e in d['meta']['tab']:
        for R,l,h,w in e.get('l',[]): i=K9.num(R,l,h);g[t-p:]+=u[i]-w;u[i]=w
    o={}
    for l in open(G.D+f'E-0194/b/q179kr1{a}.jsonl'): r=json.loads(l);o[int(r['rid'].split('_')[1])]=r['gen']
    Y=[];P=np.full((NI,n),np.nan)
    for i in range(NI):
        q=[T.decode(o[i][j:j+32]) for j in range(0,len(o[i]),32)];c=np.r_[0,np.cumsum([len(x) for x in q])];t=''.join(q);Y.append(G.one(*I[i],t));z=0
        for l in t.split('\n'):
            m=LN.match(l)
            if m and 1<=int(m[1])<=n and np.isnan(P[i,int(m[1])-1]): P[i,int(m[1])-1]=np.interp(z,c,np.minimum(32*np.arange(len(c)),len(o[i])))
            z+=len(l)+1
    return g,np.stack(Y),P
ga,Ya,Pa=load('Oa');gn,Yn,Pn=load('On');f=gn-ga;H=np.cumsum(f)/128;lots=[int(t) for t in np.flatnonzero(np.diff(np.r_[0,gn])>0)];print('lots of On at new token',lots,'| steps ahead of Oa just after each',[f[t] for t in lots],'| ahead on average',f[lots[0]:9985].mean().round(1))
k=(Ya[:,:,3]==0)&(Yn[:,:,3]==0);p=(Pa+Pn)/2;k&=np.nan_to_num(p)>=lots[0];q=np.where(k,np.nan_to_num(p),0).astype(int);d=((Ya[:,:,4]>0)*1.-(Yn[:,:,4]>0))*k;s=((Yn[:,:,0]>0)*1.-(Ya[:,:,0]>0))*k;st=lambda b:'[%.3g, %.3g]'%tuple(np.percentile(b,(2.5,97.5)))
def slope(y,x): a,b=(y*x*k).sum(1),(x*x*k).sum(1);B=(W@a)/(W@b);return a.sum()/b.sum(),B
b,B=slope(d,H[q]);b2,B2=slope(s,f[q]);print('lines both wrote after the first lot',int(k.sum()),'| deficit %.2f, slip excess %.2f a 100'%(100*d.sum()/k.sum(),100*s.sum()/k.sum()),st(100*(W@s.sum(1))/(W@k.sum(1))));print('line deficit on H: slope %.3g'%b,st(B),'| slips on f: %.3g'%b2,st(B2))
w=np.zeros_like(k)
for t in lots: w|=k&(q>=t)&(q<t+256)
L=w.sum()/k.sum();ex,sn=(s*w).sum(1),s.sum(1);r=(W@ex)/np.where(W@sn==0,np.nan,W@sn)-(W@w.sum(1))/(W@k.sum(1));R=ex.sum()/sn.sum();lo,hi=np.nanpercentile(r,(2.5,97.5));out=(s*(k&~w)).sum(1);kn=(k&~w).sum(1);O=100*(W@out)/(W@kn);print('windows of 256: share of lines %.3f, share of the slip excess %.3f, difference'%(L,R),f'[{lo:.3f}, {hi:.3f}] | slip excess outside %.2f a 100'%(100*out.sum()/kn.sum()),st(O))
e=lots+[9985]
for a,z in zip(e[:-1],e[1:]):
    for j in range(3): x=k&(q>=a+(z-a)*j/3)&(q<a+(z-a)*(j+1)/3);print('tokens %d to %d: steps ahead %.0f | deficit %.2f | slip excess %.2f a 100'%(a+(z-a)*j/3,a+(z-a)*(j+1)/3,f[int(a+(z-a)*j/3):int(a+(z-a)*(j+1)/3)].mean(),100*(d*x).sum()/x.sum(),100*(s*x).sum()/x.sum()),st(100*(W@(s*x).sum(1))/(W@x.sum(1))))
A=np.percentile(B,2.5)<=0<=np.percentile(B,97.5) or (R>=2*L and lo>0);Bd=np.percentile(O,2.5)>0 and R<=L+1e-9 or (np.percentile(O,2.5)>0 and (1-R)>=(1-L));print('VERDICT','exposure DEAD' if A else 'exposure stands','| burst DEAD' if Bd else '| burst not excluded')
