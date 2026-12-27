"""fresh164.py (host): step 164 F, THE REFITTED PRICE (refit164.py, model 'mem') ON 16 FRESH TEXTS. FROZEN 12-27 before any f164f output; constants, sets and texts are fixed by `spec`, which writes their hashes to ../fresh164_rule.txt
TEXTS   16 of the natural long answers (own_*.json, non-benchmark prompts) with 8,193 tokens whose prompt is not among the 32 texts of steps 104 to 164 and in no law specification; written under HX1017's state (src RSR). Drawn by seed 1642, 8 with the event at prompt + 1,024, 8 at prompt + 4,096
ROWS    12 a text, one event, then to 8,192 tokens: R | F8 | K, V x cheap, dear (4 layers each, ranked by p164h) x 3, 2 bit | C (the 450 state heads of f164's set C, unchanged: sets164_f164.json) | C1 = the cheaper part of C, half of its bytes, by the refitted price. C2 = C - C1 (the dearer half on top of the cheaper one; F8 cancels). 4 parts of 48 rows, about 1.0 GPU-h at f161's .25 a part
VERDICTS (damage above F8, weight S, per byte freed; texts resampled inside each event time, 10,000 draws, 95 %)
  F1 FIRST CUT, WHO GOES FIRST   C1 and C2 against the four rows 4 > 3: 8 contrasts a text, 128. PASS if the price is right in > 60 %, lower end above 50 %, AND beats BOTH constant rules (KV's 4 > 3 always first; these heads always first) with the interval of the difference above 0
  F2 CENTRE                      C against the four rows 4 > 3 together: (nats a byte of C) over (nats a byte of the four, summed), measured over forecast. PASS if the interval lies inside 1/1.5 to 1.5
  F3 SIZE                        measured over forecast of three classes: 4 > 3 (four rows summed), 3 > 2 alone (four differences), C. Each CALIBRATED if the ratio lies inside 1/1.5 to 1.5 with its interval inside 1/2 to 2
  F4 SECOND CUT ALONE            C against the four 3 > 2 steps: price right > 60 %, lower end > 50 %; the constant rule 'cheap heads first' is told beside it: a tie with it is said, no credit
FOLLOWS  F1 passes: the price may set the order of cheap heads and 4 > 3 in the main run. F1 fails and F4 passes: one fixed order (KV to 3, cheap heads, KV to 2, dear heads). Sizes are quoted as accuracy forecasts only if all of F3 are calibrated
RIVALS told, no verdict: 'one' (no constant), 'abc' (three constants). Limits: one model, fixed texts, not accuracy; F8 as the floor may be up to .3 nats too high (V cheap at 3 bit lay below it in f164)
  spec [--dry]   |   read [--dir B]   |   test DIR"""
import os,sys,json,glob,hashlib,numpy as np
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE)
import refit164 as RF,price164 as P4
F,PR=P4.F,P4.PR;SV=PR.surv(H=8192,scale=12288);SF=os.path.join(HERE,'fresh164.json');KV=[f'{r}.{z}' for r in 'KV' for z in('cheap','dear')];ci=lambda v:np.nanpercentile(v[1:],(2.5,97.5));S164=os.path.join(HERE,'sets164_f164.json')
FR=lambda P:np.array([F.cost(8)-F.cost(int(v)) for v in P['width']],float)
def texts():
    R=F.R;P={tuple(x['prompt_ids']) for i in(0,1) for x in json.load(open(R+f'r104_{i}.json'))['rows'][::5]};law=set();g={}
    for f in glob.glob(R+'*.json'):
        n=os.path.basename(f)[:-5]
        if n[:3] in('s14','s15','law') or 'law' in n or 'brn' in n: z=json.load(open(f));law|={x.get('group') for x in z.get('rows',[]) if x.get('meta',{}).get('inj')} if isinstance(z,dict) else set()
    for f in sorted(glob.glob(R+'own_[0-9]*.json')):
        for x in json.load(open(f))['rows']:
            if x['meta'].get('src')=='RSR' and tuple(x['prompt_ids']) not in P and x['group'] not in law and len(x['prompt_ids'])+len(x['hist'])>=8193 and len(x['prompt_ids'])<=256: g.setdefault(x['group'],x)
    k=sorted(g);r=np.random.default_rng(1642).permutation(len(k))[:16];assert len(r)==16;return [(dict(g[k[i]],hist=g[k[i]]['hist'][:8193-len(g[k[i]]['prompt_ids'])],seed=g[k[i]].get('seed',0),meta=dict(task='own',item=k[i])),j%2) for j,i in enumerate(r)],len(k)
def sets(P):
    k=P['a_kv'].sum(1).reshape(2,8,4).sum(2);o={}
    for r in(0,1): d=np.argsort(k[r],kind='stable');[o.__setitem__(f"{'KV'[r]}.{z}",[f"{'KV'[r]}{l}.{h}" for l in sorted(c.tolist()) for h in range(4)]) for z,c in(('cheap',d[:4]),('dear',d[4:]))]
    C=json.load(open(S164))['state']['C'];b=FR(P);G=(RF.Price(P,100,SV).G(1152)+RF.Price(P,100,SV).G(4224))/2;c=sorted(C,key=lambda x:(P['a_st'][x]*G[2+P['band'][x]]/b[x],x));s=np.cumsum(b[c]);return dict(o,C=sorted(C),C1=sorted(c[:int(np.searchsorted(s,s[-1]/2))+1]))
def fore(P,u,p,n,L,model):
    """weighted forecast of a row over the L tokens after n"""
    A=RF.Price(P,p,SV[:n-p+1+L],model);st,kv=A.st(n),A.kv(n);i={P4.name(j):j for j in range(64)};return sum(st[int(a[1:])] if a[0]=='h' else kv[i[a],0]+(kv[i[a],1] if w==2 else 0) for a,w in u if a!='F8')
def rows(): return [('F8',None)]+[(f'{k}.{w}',(k,w)) for k in KV for w in(3,2)]+[('C',('C',0)),('C1',('C1',0))]
def units(S,q): return [['F8',0]] if q is None else [[u,q[1]] for u in S[q[0]]] if q[0][0] in 'KV' else [[f'h{x}',0] for x in S[q[0]]]
def freed(S,q,P):
    if q is None: return 0.,0.
    if q[0][0]=='C': return float(FR(P)[S[q[0]]].sum()),0.
    d=4096.*16+(0 if q[1]==3 else 16*(3840. if q[0][0]=='K' else 4096.));return 0.,d
def spec(dry):
    P=RF.load();assert str(P['src'])=='p164h','the own codec\'s price first';T,n0=texts();S=sets(P);print(f'{n0} fresh texts to draw from; drawn',[(x['group'],h,len(x['prompt_ids'])) for x,h in T]);print('layers of the cheap four',{k:sorted({int(u[1]) for u in S[k]}) for k in KV if 'cheap' in k},'| C',len(S['C']),'C1',len(S['C1']),'heads, bytes',FR(P)[S['C']].sum(),FR(P)[S['C1']].sum())
    acc={}
    for x,h in T:
        p=len(x['prompt_ids']);n=F.event(p,h);L=8193-1-n;m=F.blk(n);W=SV[np.arange(n,n+L)-(p-1)];bl=np.array([F.blk(t) for t in range(n+1,n+1+L)]);v={}
        for nm,q in rows()[1:]: a,b=freed(S,q,P);v[nm]=(fore(P,units(S,q),p,n,L,'mem'),((a+b*bl)*W).sum()/W.sum())
        v['C2']=tuple(a-b for a,b in zip(v['C'],v['C1']));[acc.setdefault((h,k),[]).append(z) for k,z in v.items()];[acc.setdefault((h,k+'.2-3'),[]).append(tuple(a-b for a,b in zip(v[k+'.2'],v[k+'.3']))) for k in KV]
    for h in(0,1): print('forecast, event',('early','late')[h],'nats (nats a MB):',', '.join(f'{k} {np.mean([z[0] for z in q]):.2f} ({1e6*np.mean([z[0]/z[1] for z in q]):.2f})' for (t,k),q in acc.items() if t==h))
    json.dump(dict(sets=S,texts=[[x['group'],h] for x,h in T],src=str(P['src'])),open(SF,'w'))
    if dry: return
    import mk164 as M4;UN,UB4=M4.UN,M4.UB4;MK,L_,FAR=M4.MK,M4.MK.L,M4.FAR;E8=[x for x in range(768) if M4.M8.W2[x]==8];assert not glob.glob(PR.D+'b/f164f_*'),'output on file';R=[]
    for x,h in T:
        p=len(x['prompt_ids']);n=F.event(p,h);r=MK.row(x,'R',L_,FAR);r['meta']['fork']=dict(role='fresh',h=h,t=n,set='R',u=[],freed=0,freed_block=0);o=[r]
        for nm,q in rows():
            u=units(S,q);H=E8 if q is None else [int(a[1:]) for a,_ in u if a[0]=='h'];U=[(a,w) for a,w in u if a[0] in 'KV'];e={}
            if H: e['s']=[sorted(H)]
            if U: e['l']=[M4.ev(UN.index(a),w) for a,w in U]
            d=sum(UB4[4][UN.index(a)]-UB4[w][UN.index(a)] for a,w in U);f=d*M4.blk(n)+(sum(M4.FREE[v] for v in H) if q else 0);a,b=freed(S,q,P);assert d==b and f==a+b*M4.blk(n),(nm,d,b,f,a);y=M4.M8.tab(x,nm,{n:e},L_,FAR);y['meta']['fork']=dict(role='fresh',h=h,t=n,set=nm,u=u,freed=f,freed_block=d);A,B=M4.walk({n:e},p,L_),M4.walk({},p,L_);assert A[n-1][1]==B[n-1][1] and all(B[t][1]-A[t][1]==f+d*(M4.blk(t)-M4.blk(n)) for t in(n,n+1,n+500,L_));o.append(y)
        R.append(o)
    o=sorted(range(16),key=lambda i:len(T[i][0]['prompt_ids']))
    for i in range(4): r=[y for j in o[4*i:4*i+4] for y in R[j]];assert len(r)==48 and len({y['rid'] for y in r})==48;MK.put(f'f164f_{i:02d}',r)
    q=[os.path.join(HERE,k) for k in('fresh164.py','refit164.py','refit164.npz','price164.py','fresh164.json')]+sorted(glob.glob(F.R+'f164f_*.json'));import time;open(os.path.join(HERE,'..','fresh164_rule.txt'),'w').write(f"FROZEN {time.strftime('%F %T')}, no f164f output on file\n{__doc__}\n\nsha256\n"+'\n'.join(f"{hashlib.sha256(open(k,'rb').read()).hexdigest()}  {k}" for k in q)+'\n');print('rule and hashes: fresh164_rule.txt')
def read(B,P=None,nb=10000,quiet=False):
    P=P or RF.load();say=(lambda *a:None) if quiet else print;S=json.load(open(SF));T=P4.forks(B,'fresh',('f164f_',));assert len(T)==16 and {t[0] for t in T}=={g for g,_ in S['texts']};h=np.array([t[1] for t in T]);r=np.random.default_rng(1643);W=np.zeros((nb+1,16));W[0]=1
    for t in(0,1): q=np.nonzero(h==t)[0];W[1:,q]=r.multinomial(len(q),np.ones(len(q))/len(q),nb)
    D,C,Y=[],{m:[] for m in RF.MODELS},[]
    for g,_,n,p,d,_ in T:
        L=len(d['R'][1]);w=SV[np.arange(n,n+L)-(p-1)];x=lambda s:float(w@d[s][1]);f8=x('F8');bl=np.array([F.blk(t) for t in range(n+1,n+1+L)]);by=lambda m:((m['freed']+m['freed_block']*(bl-F.blk(n)))*w).sum()/w.sum()/1e6;nm=[s for s in d if s not in('R','F8')];dm={s:x(s)-f8 for s in nm};b={s:by(d[s][0]) for s in nm};c={m:{s:fore(P,d[s][0]['u'],p,n,L,m) for s in nm} for m in RF.MODELS}
        for z in(dm,b,*c.values()): z['C2']=z['C']-z['C1'];[z.__setitem__(k+'.s',z[k+'.2']-z[k+'.3']) for k in KV]
        D.append(dm);Y.append(b);[C[m].append(c[m]) for m in C]
    g=lambda v,k=100,u=' %':f'{k*v[0]:.0f}{u} [{k*ci(v)[0]:.0f}, {k*ci(v)[1]:.0f}]';q2=lambda v:f'{v[0]:.2f} [{ci(v)[0]:.2f}, {ci(v)[1]:.2f}]'
    def share(st,kv,m): return np.array([[float((c[s]/b[s]<c[k]/b[k])==(d[s]/b[s]<d[k]/b[k])) for s in st for k in kv] for d,b,c in zip(D,Y,C[m])]),np.array([[float(d[s]/b[s]<d[k]/b[k]) for s in st for k in kv] for d,b in zip(D,Y)])
    k3=[k+'.3' for k in KV];ks=[k+'.s' for k in KV];a,s=share(('C1','C2'),k3,'mem');m,st=W@a.mean(1)/16,W@s.mean(1)/16;d1,d2=m-(1-st),m-st;f1=bool(m[0]>.6 and ci(m)[0]>.5 and ci(d1)[0]>0 and ci(d2)[0]>0);say(f"F8 {np.mean([float(SV[np.arange(t[2],t[2]+len(t[4]['R'][1]))-(t[3]-1)]@t[4]['F8'][1]) for t in T]):.2f} nats a text\nF1 FIRST CUT  price right {g(m)} of 128; KV first {g(1-st)}, heads first {g(st)}; price minus KV first {g(d1,u='')}, minus heads first {g(d2,u='')} points; C1 cheaper than 4>3 in {100*s[:,:4].mean():.0f} %, C2 in {100*s[:,4:].mean():.0f} %; told: "+', '.join(f"{x} {g(W@share(('C1','C2'),k3,x)[0].mean(1)/16)}" for x in('one','abc'))+f"\n  FROZEN READING: {'PASS' if f1 else 'NOT PASSED'}")
    tot=lambda Z,ks_:np.array([sum(z[k] for k in ks_) for z in Z]);pb=lambda Z:((W@tot(Z,['C']))/(W@tot(Y,['C'])))/((W@tot(Z,k3))/(W@tot(Y,k3)));R=pb(D)/pb(C['mem']);f2=bool(ci(R)[0]>=1/1.5 and ci(R)[1]<=1.5);say(f'F2 CENTRE  C over 4 > 3, nats a byte: measured {q2(pb(D))}, forecast {pb(C["mem"])[0]:.2f}, ratio {q2(R)}\n  FROZEN READING: {"PASS" if f2 else "NOT PASSED"}');f3=[]
    for nm,k in(('4 > 3',k3),('3 > 2 alone',ks),('C',['C'])): v={x:(W@tot(D,k))/(W@tot(C[x],k)) for x in C};ok=bool(1/1.5<=v['mem'][0]<=1.5 and ci(v['mem'])[0]>=.5 and ci(v['mem'])[1]<=2);f3.append(ok);say(f'F3 SIZE  {nm}: measured over forecast {q2(v["mem"])} ({tot(D,k).mean():.2f} nats): {"CALIBRATED" if ok else "NOT CALIBRATED"}; told: one {q2(v["one"])}, abc {q2(v["abc"])}')
    a,s=share(('C',),ks,'mem');m,st=W@a.mean(1)/16,W@s.mean(1)/16;f4=bool(m[0]>.6 and ci(m)[0]>.5);say(f"F4 SECOND CUT ALONE  price right {g(m)} of 64, cheap heads first {g(st)}\n  FROZEN READING: {'PASS' if f4 else 'NOT PASSED'}{', no better than the constant rule' if f4 and ci(m-st)[0]<=0 else ''}");say('   by row, nats a MB measured (forecast):',', '.join(f"{k} {np.mean([d[k]/b[k] for d,b in zip(D,Y)]):.2f} ({np.mean([c[k]/b[k] for c,b in zip(C['mem'],Y)]):.2f})" for k in('C1','C','C2',*k3,*ks)));return f1,f2,all(f3),f4
def test(B):
    """synthetic: truth = model 'mem' | the same with V cheap at 3 bit .2 nats below the floor, as f164 showed | state damage x 4 | order inside C lost; text factor .4, row noise .03, floor 3 nats"""
    P=RF.load();X=[x for f in sorted(glob.glob(F.R+'f164f_*.json')) for x in json.load(open(f))['rows']];assert len(X)==192;r=np.random.default_rng(9);o={};R0=F.R;F.R=os.path.join(B,'s/');os.makedirs(F.R,exist_ok=True);json.dump(dict(rows=X),open(F.R+'f164f_00.json','w'))
    i={P4.name(j):j for j in range(64)}
    for nm in('true','true, V cheap 4>3 below floor','state x 4','order in C lost'):
        for rep in range(25):
            kl=np.full((192,8193),np.nan);t={}
            for j,x in enumerate(X):
                p=len(x['prompt_ids']);e=p-1+x['n_end'];k=x['meta']['fork'];n=k['t'];kl[j,p-1:e]=0
                if k['set']=='R': continue
                A=RF.Price(P,p,SV);L=e-n;pr=np.zeros(5);f=t.setdefault(x['group'],(np.exp(r.normal(-.08,.4)),6e-4*np.exp(r.normal(0,.3))))
                for a,w in k['u']:
                    if a[0]=='h': pr[2+P['band'][int(a[1:])]]+=P['a_st'][int(a[1:])]*(4 if nm=='state x 4' else 1)
                    elif a!='F8': pr[0]+=P['a_kv'][i[a],0];pr[1]+=P['a_kv'][i[a],1] if w==2 else 0
                if nm=='order in C lost' and k['set']=='C1': q=P['a_st'][[int(a[1:]) for a,_ in next(y for y in X if y['group']==x['group'] and y['meta']['fork']['set']=='C')['meta']['fork']['u']]];pr[:]=0;pr[4]=q.sum()*.6;pr[3]=q.sum()*.1
                y=f[1]+f[0]*(pr@A.pr[:,:L]);y=y-(.2/SV[np.arange(n,e)-(p-1)].sum() if 'below' in nm and k['set']=='V.cheap.3' else 0);kl[j,n:e]=y*np.exp(r.normal(0,.03))
            np.savez(os.path.join(B,'f164f_00.jsonl.r157.npz'),kl=kl,rids=np.array([x['rid'] for x in X]));rep==0 and print('---',nm);o.setdefault(nm,[]).append(read(B,P,1000,rep>0))
    F.R=R0;v={k:np.mean(q,0).round(2).tolist() for k,q in o.items()};print('share of 25 runs given F1 F2 F3 F4:',v);return v
if __name__=='__main__':
    v=sys.argv[1:]
    if v[0]=='spec': spec('--dry' in v)
    elif v[0]=='test': test(v[1])
    else: read(v[v.index('--dir')+1] if '--dir' in v else PR.D+'b/')
