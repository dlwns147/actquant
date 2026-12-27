"""exch164m.py [--dir B] | test DIR (host, numpy): step 164 M, THE FROZEN TEST of middle widths on A2, 16 withheld texts of f164m. FROZEN 12-27 before any f164m output. Sets: sets164m.json, chosen on the prices of the 16 fit texts
DAMAGE of a row = sum over the tokens after its event of S KL(R || row) MINUS the same of row F8 of its text (the floor, once an event). Texts resampled inside each event time, 10,000 draws, 95 % intervals
V1 CHOICE  M against L (6, 4, last allowed against last only) at 4.5, 5.5, 6.5 MB: summed damage of the three M rows over that of the three L rows. HOLDS if the upper end is below 1. Not shown = no middle widths in the main run. By budget: told
V2 ORDER   D6 (350 heads stopped at 6 bit) against Blo and Bhi (equal bytes at the last width, priced 1/3 and 3 times D6), 32 pairs: the price has to name the cheaper row in > 60 % with the lower end above 50 %. 'Middle always' and 'last always' get both sides right in no text (50 % if the price is right)
           V1 without V2: middle widths may be used, but 'the price decides which heads stop there' is not claimed
V3 SIZE    (L - M) measured over forecast: told, no verdict (accuracy forecasts may use the size only if the interval lies inside 1/2 to 2)
SHAPE      S6, S4 over SL of the same 60 heads, measured beside forecast: told
FLOOR      forecast without any constant: F8 = 2 x 1/2 I(8 bit) summed over the 768 heads of the SAME text (why_floor164.py), first 2,048 tokens. HOLDS if the median over the withheld texts of measured over forecast lies in .8 to 1.25 with its interval inside 2/3 to 1.5; else the floor's cause stays open. It changes no other reading
Limits: one model, fixed texts, not accuracy; the state alone (KV at 4 bit in all rows)"""
import os,sys,json,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE)
import price164 as P4,solve164m as S
F,PR=P4.F,P4.PR;ci=lambda v:np.nanpercentile(v[1:],(2.5,97.5));BUD=('4.5','5.5','6.5');SV=PR.surv(H=8192,scale=12288);NEED={'R','F8','S6','S4','SL','D6','Blo','Bhi'}|{a+b for a in 'ML' for b in BUD}
def eight(): D=F.D+'E-0191/out/f/';q='p164h' if P4.whole() else 'p103_KIVI';z=lambda s,k:np.concatenate([np.load(D+f'{q}_s{s}_{p}.npz')[k] for p in P4.PARTS]);I=np.mean([z(s,'st_I') for s in(0,1) if os.path.exists(D+f'{q}_s{s}_24-32.npz')],0).sum(-1)/2/2048;r=[x[:-2] for x in z(0,'rids')];return {x:2*I[i,...,4].reshape(I.shape[1],-1).sum(-1) for i,x in enumerate(r)}
def table(B,P,D,E):
    T=P4.forks(B,'test',('f164m_',));assert len(T)==16;o=[]
    for g,h,n,p,d,_ in T:
        assert NEED<=set(d),(g,NEED-set(d));A=P4.Price(P,p,SV);w=SV[np.arange(n,n+len(d['R'][1]))-(p-1)];G=A.G(n)[0];x=lambda s:float((w*d[s][1]).sum());fl=x('F8');pr=lambda s:G*sum(D[int(a[1:]),S.IX[int(v) if v else int(P['width'][int(a[1:])])]] for a,v in d[s][0]['u'])
        o.append(dict(g=g,h=h,D={s:x(s)-fl for s in NEED-{'R','F8'}},P={s:pr(s) for s in NEED-{'R','F8'}},B={s:d[s][0]['freed'] for s in NEED-{'R','F8'}},F=fl,f8=float(d['F8'][1][:2048].mean()),e8=float(E[g][min(h,len(E[g])-1)])))
    return o
def read(B,f=P4.OUT,nb=10000,quiet=False):
    P=P4.load(f);D=S.levels(P4.widths()[0]);T=table(B,P,D,eight());h=np.array([t['h'] for t in T]);r=np.random.default_rng(1640);W=np.zeros((nb+1,16));W[0]=1;say=(lambda *a:None) if quiet else print
    for t in(0,1): q=np.nonzero(h==t)[0];W[1:,q]=r.multinomial(len(q),np.ones(len(q))/len(q),nb)
    v=lambda k,s:np.array([t[k][s] for t in T]);sm=lambda k,a,b=BUD:sum(v(k,a+x) for x in b);sh=lambda x:f'{x[0]:.2f} [{ci(x)[0]:.2f}, {ci(x)[1]:.2f}]';rat=lambda a,b:(W@a)/(W@b)
    for t in T:
        for a,b in [('M'+x,'L'+x) for x in BUD]+[('D6','Blo'),('D6','Bhi')]: assert abs(t['B'][a]-t['B'][b])<12000,(a,b,'bytes')
    R=rat(sm('D','M'),sm('D','L'));v1=bool(ci(R)[1]<1);say(f"floor (F8) nats a text: mean {np.mean([t['F'] for t in T]):.2f}\nV1 CHOICE  M over L {sh(R)}, forecast {rat(sm('P','M'),sm('P','L'))[0]:.2f}; by budget "+', '.join(f"{x} MB {sh(rat(v('D','M'+x),v('D','L'+x)))} (M {v('D','M'+x).mean():.2f}, L {v('D','L'+x).mean():.2f} nats)" for x in BUD)+f'\n  FROZEN READING: {"HOLDS" if v1 else "NOT SHOWN: no middle widths in the main run"}')
    y=np.array([[(v('P',b)>v('P','D6'))==(v('D',b)>v('D','D6'))] for b in('Blo','Bhi')])[:,0].T.astype(float);s=W@y.mean(1)/16;v2=bool(s[0]>.6 and ci(s)[0]>.5);say(f"V2 ORDER   price right {sh(100*s)} % of 32 pairs; side by side Blo {100*y[:,0].mean():.0f} %, Bhi {100*y[:,1].mean():.0f} %; Blo over D6 {sh(rat(v('D','Blo'),v('D','D6')))} (forecast {rat(v('P','Blo'),v('P','D6'))[0]:.2f}), Bhi over D6 {sh(rat(v('D','Bhi'),v('D','D6')))} (forecast {rat(v('P','Bhi'),v('P','D6'))[0]:.2f})\n  FROZEN READING: {'ORDERED' if v2 else 'NOT ORDERED'}")
    z=rat(sm('D','L')-sm('D','M'),sm('P','L')-sm('P','M'));v3=bool(ci(z)[0]>=.5 and ci(z)[1]<=2);say(f'V3 SIZE    gain of M measured over forecast {sh(z)}: {"usable" if v3 else "not usable"} as a size\nSHAPE      of 8 > last: at 6 bit {sh(rat(v("D","S6"),v("D","SL")))} (forecast {rat(v("P","S6"),v("P","SL"))[0]:.2f}), at 4 bit {sh(rat(v("D","S4"),v("D","SL")))} (forecast {rat(v("P","S4"),v("P","SL"))[0]:.2f}); 8 > last {v("D","SL").mean():.2f} nats, forecast {v("P","SL").mean():.2f}')
    q=np.array([t['f8']/t['e8'] for t in T]);ix=np.array([np.repeat(np.arange(16),w.astype(int)) for w in W]);m=np.median(q[ix],1);v4=bool(.8<=m[0]<=1.25 and ci(m)[0]>=2/3 and ci(m)[1]<=1.5);say(f'FLOOR      measured over 2 x the price at 8 bit, median text {sh(m)}: {"HOLDS" if v4 else "OPEN"}');return v1,v2,v3,v4
def test(B):
    """records from known prices. Row noise = what four groups without any price show in f163m's fit texts (put in as NOISE), text factor .5 in logs"""
    os.makedirs(B,exist_ok=True);g=np.random.default_rng(5);P=P4.load();w=P['width'].astype(int);D=S.levels(P4.widths()[0]);Z=json.load(open(HERE+'/sets164m.json'))['rows'];E=eight();R0=F.R;F.R=os.path.join(B,'s/');os.makedirs(F.R,exist_ok=True);X=[]
    for x,role,h,k in F.design():
        p=len(x['prompt_ids']);n=F.event(p,h);end=min(8192,n+7000)
        for s in['R','F8',*Z]: u=[] if s=='R' else [['F8',0]] if s=='F8' else [[f'h{a}',v] for v,q in((6,Z[s]['6']),(4,Z[s]['4']),(0,Z[s]['L'])) for a in q];X.append(dict(rid=f"{x['group']}_{s}",group=x['group'],prompt_ids=[0]*p,n_end=end-p+1,meta=dict(fork=dict(role=role,h=h,t=n,set=s,u=u,freed=sum(S.cost(8)-S.cost(v or int(w[int(a[1:])])) for a,v in u if a!='F8'),freed_block=0))))
    json.dump(dict(rows=X),open(F.R+'f164m_00.json','w'));out={}
    for nm in('true','last as good as middle','order lost','floor other'):
        for rep in range(40 if nm=='true' else 12):
            kl=np.full((len(X),max(len(x['prompt_ids'])+x['n_end'] for x in X)),np.nan);tf={};fl={}
            for i,x in enumerate(X):
                p=len(x['prompt_ids']);e=p-1+x['n_end'];k=x['meta']['fork'];n=k['t'];kl[i,p-1:e]=0
                if k['set']=='R': continue
                f=fl.setdefault(x['group'],E[x['group']][k['h']]*(3 if nm=='floor other' else 1)*np.exp(g.normal(0,.1)));t=tf.setdefault(x['group'],np.exp(g.normal(-.125,.5)));a=0. if k['set']=='F8' else sum(D[int(b[1:]),S.IX[v or int(w[int(b[1:])])]] for b,v in k['u'])
                if nm=='last as good as middle' and k['set'][0]=='M': a=sum(D[int(b[1:]),S.IX[v or int(w[int(b[1:])])]] for b,v in next(y for y in X if y['group']==x['group'] and y['meta']['fork']['set']=='L'+k['set'][1:])['meta']['fork']['u'])
                if nm=='order lost' and k['set'] in('Blo','Bhi'): a=D[[z for z in range(768)],3].sum()*.8
                L=e-n;pr=P4.Price(P,p,SV).pr[0][:L];kl[i,n:e]=(f+a*t*pr)*np.exp(g.normal(0,NOISE))
            np.savez(os.path.join(B,'f164m_00.jsonl.r157.npz'),kl=kl,rids=np.array([x['rid'] for x in X]))
            if rep==0: print('---',nm)
            out.setdefault(nm,[]).append(read(B,nb=1000,quiet=rep>0))
    F.R=R0;o={k:np.mean(v,0).round(2).tolist() for k,v in out.items()};print('share of simulated runs in which V1 V2 V3 FLOOR are given:',o);assert o['true'][0]>.8 and o['true'][1]>.8 and o['last as good as middle'][0]<=.1 and o['order lost'][1]<=.2 and o['floor other'][3]==0;print('exch164m TEST PASS')
NOISE=.03
if __name__=='__main__':
    v=sys.argv[1:]
    if v[:1]==['test']: test(v[1])
    else: read(v[v.index('--dir')+1] if '--dir' in v else PR.D+'b/')
