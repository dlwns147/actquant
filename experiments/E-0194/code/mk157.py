"""mk157.py (host or container; python3): step 157a, seven whole schedules and the reference R on the 32 fixed texts of steps 104 / 141 (own texts of the exact state, not benchmark). Driver joint157.py. Formulas of mk144.py, mk148.py, mk152.py, mk140h.py, mk140.py (imported, not edited)
  spec     j157_{0..3}: 8 texts x 8 rows (JK R JC JL JI JS K S), forced to 8,192 cached tokens. Limit of a text = mk140.cap(prompt, 8192) = lowest plan at prompt + 8,192 tokens + 32,768 B, the same for all seven; R has none, JC is charged HX1017's state only
           s157: smoke, 2 texts x 9 rows (R twice) to 1,800 tokens under one artificial limit; s157k / i / l / s / c = the same rows on joint144 / joint148 / joint152 / joint138 / ref144.py; c157: CPU test, 1 text. Walks every ledger first, prints where each schedule lowers and the same on N8
  ledger   Row of joint157.py against the formulas on many prompts and limits (torch free)
  check SPEC..   j107.npz against the formulas at every token (bytes, blocks at 4 / 3 / 2 bit, conversion), never over the limit except JC (charged bytes never over, real bytes + 7,600,384) and R; r157.npz: R = 0, every schedule = R bit for bit before its bits first differ, and not after
  same     the smoke against the five drivers: log p and first choice at every token, crc of the stored codes at every block, ledger, widths, conversion"""
import json,os,sys
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE)
import mk144 as Z,mk148,mk152
M,K,R,E,Y,rd=Z.M,Z.K,Z.R,Z.E,Z.Y,Z.rd;PB,UB,WIN,blk,b8,b4,b2=Z.PB,Z.UB,Z.WIN,Z.blk,Z.b8,Z.b4,Z.b2;OVER=UB-PB;FAR=1<<40;L=8192
KIND=dict(JK='HjK',R='HkR',JC='HkC',JL='HjL',JI='HjI',JS='HjS',K='HKs',S='SPs');ARM=list(KIND);SEC=('K','S')      # SEC: HX1017 state from the first prompt token
def sim(a,p,end,m):
    """{n: ([blocks at 4, 3, 2 bit], charged bytes, state at 8 bit)}; None = does not fit"""
    if a=='S': return {n:([0,0,v[1]],v[2],False) if v[2]<=m else None for n,v in M.simS(p,end,m).items()}
    if a=='R': return {n:([blk(n),0,0],UB+WIN+blk(n)*b8,True) for n in range(p+1,end+1)}
    if a in('K','JC'): return {n:v and (v[0],v[1],a=='JC') for n,v in Y.simH('H',p,end,m).items()}
    return mk152.simJ(KIND[a],p,end,m)
def events(F):
    """cached tokens at the first block at 3 bit, at 2 bit, the state's conversion, no block left at 4 bit, all at 2 bit (-1 never)"""
    f=lambda g:next((n for n,v in F.items() if g(v)),-1);return dict(kv3=f(lambda v:v[0][1]),kv2=f(lambda v:v[0][2]),state=f(lambda v:not v[2]),no4=f(lambda v:sum(v[0]) and not v[0][0]),all2=f(lambda v:v[0][2] and v[0][2]==sum(v[0])))
def differ(a,F):
    """first position whose read is under other bits than R's (the bits after n tokens serve position n); prompt - 1 where the prompt was already read so"""
    return min(F)-2 if a in SEC else next((n for n,v in F.items() if v[0][1] or v[0][2] or not v[2]),1<<30)
def texts():
    T=[x for i in(0,1) for x in rd(f'r104_{i}')['rows'][::5]];assert len({x['group'] for x in T})==32 and all(x['rid'].endswith('_E') and len(x['prompt_ids'])+len(x['hist'])==L+1 for x in T);return T
np_med=lambda v:sorted(v)[len(v)//2]
def row(x,a,end,m,j=None,tag=None):
    p=len(x['prompt_ids']);h=x['hist'][:end-p+1];assert len(h)==end-p+1;return dict(rid=f"{x['group']}_{tag or a}",group=x['group'],prompt_ids=x['prompt_ids'],hist=h,kind='Q',t_b=len(h),actions=[],sched=[[1,['rsr']]],after='forced',seed=x['seed'],n_end=len(h),klref=None,meta=dict(arm=tag or a,j=j or KIND[a],M=FAR if a=='R' else m,task=x['meta']['task'],item=x['meta']['item']))
def put(n,rows,**k): json.dump(dict(k or Z.head(),rows=rows),open(R+n+'.json','w'));print(n,len(rows),'rows')
def walk(X,lim,end,show=True):
    G={a:{} for a in ARM}
    for x in X:
        p=len(x['prompt_ids']);m=lim(p)
        for a in ARM:
            F=sim(a,p,end(p),m);assert None not in F.values() and (a=='R' or max(v[1] for v in F.values())<=m),(a,x['group'],'does not fit')
            for k,v in events(F).items(): G[a].setdefault(k,[]).append(v)
    med=lambda v:'-' if max(v)<0 else f'{sorted(v)[len(v)//2]} [{min(v)}, {max(v)}]'
    for a in ARM*show: print(f'  {a:2} '+' | '.join(f'{k} {med(v)}' for k,v in G[a].items()))
    return G
def rowcls():
    """Row of joint157.py, torch free"""
    import joint157 as J;s=J.text()[0];i=s.index("HB=lambda j,w:");j=s.index("# ------",i);ns=dict(B2=M.B2,B3=K.B3,WIN=WIN,T1=K.T1,LS=PB,XB=UB,PQB=K.PQ);a=s.index("HK=('HKs'");exec(s[a:s.index("LS=",a)],ns);exec(s[i:j],ns);assert ns['ARMS']==('SPs',)+ns['HK'] and set(KIND.values())==set(ns['ARMS']);return ns['Row']
def places(P,l):
    """{arm: [(state, first block to 3 bit, first to 2 bit) of each prompt length]}, written tokens, -1 never within l; by the driver's Row, block by block"""
    Row=rowcls();o={a:[] for a in ARM if a not in 'RS'}
    for a in o:
        for p in P:
            r=Row(KIND[a],blk(p),M.cap(p,l),p);e=[0 if a in SEC else -1,-1,-1]
            for n in range((p//128+1)*128,p+l+1,128):
                if blk(n)-len(r.b)>0: r.add(blk(n)-len(r.b),n)
                for i,c in enumerate((not r.x,3 in r.b,2 in r.b)): e[i]=n-p if c and e[i]<0 else e[i]
            o[a].append(e)
    return o
def n8(): N=json.load(open(M.PAN+'N8.json'));return N if isinstance(N,list) else N['items']
def spec():
    T=texts();lim=lambda p:M.cap(p,L);print('32 texts, prompts',min(len(x['prompt_ids']) for x in T),'to',max(len(x['prompt_ids']) for x in T),'; limits',min(lim(len(x['prompt_ids'])) for x in T),'to',max(lim(len(x['prompt_ids'])) for x in T),'B; every schedule fits to the horizon prompt + 8,192; events in cached tokens');G=walk(T,lim,lambda p:p+L)
    for i in range(4): put(f'j157_{i}',[row(x,a,L,lim(len(x['prompt_ids']))) for x in T[i::4] for a in ARM])
    for nm,X,l in(('here',T,L),('N8',n8(),12288)): print(f'written tokens at the state\'s conversion / first block to 3 bit / to 2 bit, median (share of {l}), {nm}, {len(X)} texts:',{a:' / '.join('never' if max(w)<0 else f'{np_med(w)} ({np_med(w)/l:.3f})' for w in zip(*v)) for a,v in places([len(x['prompt_ids']) for x in X],l).items()})
    e=1800;m=UB+WIN+3*b2+1000;S=[T[0],T[1]];print('smoke, limit',m);G=walk(S,lambda p:m,lambda p:e)
    for a in ARM:
        if a not in 'RS': assert min(min(G[a][k]) for k in(('kv3','kv2') if a in('K','JC') else ('kv3','kv2','state')))>0,(a,'a stage is missing')
    F=sim('JL',57,e,m);z=events(F)['state'];assert F[e][0][2]>F[z][0][2],'JL: no lowering after the conversion'
    q=lambda f,X=S:[row(x,a,e,m,f(a),t) for x in X for a,t in[(a,a) for a in ARM]+[('R','R2')]];put('s157',q(lambda a:None));put('c157',q(lambda a:None,S[:1]))
    old=lambda x:lambda a:{'JK':'HjK','R':'HjK','JC':'HKs','JL':x if x=='HjL' else 'HjK','JI':x if x=='HjI' else 'HjK','JS':'HjS','K':'HKs','S':'HKs'}[a]
    put('s157k',q(old('')));put('s157i',q(old('HjI')));put('s157l',q(old('HjL')));put('s157s',q(lambda a:'SPs'),**Z.hx);put('s157c',q(lambda a:'HKs'),plan='U8',cmp='U8h',mode='gen',pb=PB,real=UB,kv2='signed',cvt='slope')
def ledger():
    Row=rowcls();N={a:0 for a in ARM}
    for a in ARM:
        for p in(28,57,129,166,385,900):
            for l in(1500,5120,8192):
                for x in(0,32768,1000000,3000000,9000000):
                    m=PB+WIN+x+b2*blk(p+l);F=sim(a,p,p+l,m)
                    if None in F.values(): continue
                    r=Row(KIND[a],blk(p),FAR if a=='R' else m,p);N[a]+=1
                    for n in range(p+1,p+l+1):
                        if blk(n)-len(r.b): r.add(blk(n)-len(r.b),n)
                        assert ([r.b.count(w) for w in(4,3,2)],r.now(),r.x)==F[n],(a,p,l,x,n,F[n],r.b,r.now(),r.x)
                    assert (r.sx or -1)==(-1 if a in SEC else events(F)['state'])
    print('Row = the formulas at every token, cases',N,'PASS');assert min(N.values())>30
def arm(x): return x['meta']['arm'].replace('R2','R')
def ledgers(q,d,A=arm):
    import numpy as np;t=ov=0;assert q['rids'].tolist()==[x['rid'] for x in d['rows']]
    for r,x in enumerate(d['rows']):
        a=A(x);p=len(x['prompt_ids']);la=int(q['last'][r]);m=x['meta']['M'];F=sim(a,p,la,m);assert la==p+x['n_end']-1 and q['plen'][r]==p and int(q['M'][r])==m
        w=np.array([F[n][0] for n in range(p+1,la+1)]);b=np.array([F[n][1] for n in range(p+1,la+1)]);s=slice(p+1,la+1);assert (q['ledger'][r,s]==b).all() and b.max()<=m,(x['rid'],'bytes');assert (q['pw'][r,s,:3]==w).all() and not q['pw'][r,s,3:].any() and (q['n2'][r,s]==w[:,2]).all(),(x['rid'],'widths')
        z=p if a in SEC else events(F)['state'];assert int(q['state'][r])==z,(x['rid'],'conversion',int(q['state'][r]),z);t+=len(b)
        if a=='JC': ov=max(ov,int(b.max()+OVER-m))
    return t,ov
def curves(z,d):
    import numpy as np;k=z['kl'];W={};bad=[]
    for r,x in enumerate(d['rows']):
        a=arm(x);p=len(x['prompt_ids']);e=p+x['n_end']-1;s=slice(p-1,e);ref=next(i for i,y in enumerate(d['rows']) if y['group']==x['group'] and y['meta']['arm']=='R');assert z['rids'][r]==x['rid'] and np.isfinite(k[r,s]).all() and np.isnan(k[r,:p-1]).all() and np.isnan(k[r,e:]).all(),x['rid']
        c=min(e,differ(a,sim(a,p,e,x['meta']['M'])));eq=lambda u,v:all(np.array_equal(z[n][r,u:v],z[n][ref,u:v]) for n in('lp','lp1','top1','te'))
        if (k[r,p-1:c]!=0).any() or not eq(p-1,c): bad.append((x['rid'],'differs from R before its bits do',c,p-1+int(np.argmax(k[r,p-1:c]!=0))))
        if a!='R' and not(c<e and k[r,c:min(e,c+64)].max()>1e-9): bad.append((x['rid'],'is still R after its bits differ',c))
        W.setdefault(x['meta']['arm'],[]).append(c if c<e else -1)
    assert not bad,bad[:6];return W
def check(n):
    import numpy as np;d=rd(n);o=E+n+'.jsonl';t,ov=ledgers(dict(np.load(o+'.j107.npz').items()),d);W=curves(np.load(o+'.r157.npz'),d);print(n,f'bytes, widths and conversions = the formulas at all {t} row-tokens, never over the limit (charged); JC by its real bytes up to {ov} B over, R has no limit\n  R = itself exactly; every schedule = R bit for bit before position',{a:(min(v),max(v)) for a,v in W.items()},'and differs after it PASS')
def same():
    import numpy as np;bad=0;q=dict(np.load(E+'s157.jsonl.j107.npz').items());z=dict(np.load(E+'s157.jsonl.r157.npz').items());X=rd('s157')['rows'];assert z['crc'].ndim==3
    for r,x in enumerate(X):      # R against itself in another row
        if x['meta']['arm']=='R2': i=r-1-ARM[::-1].index('R');assert X[i]['meta']['arm']=='R' and X[i]['group']==x['group'];s=slice(len(x['prompt_ids'])-1,len(x['prompt_ids'])+x['n_end']-1);ok=(z['kl'][r,s]==0).all() and all(np.array_equal(z[k][r,s],z[k][i,s]) for k in('lp','lp1','top1','te')) and np.array_equal(z['crc'][r],z['crc'][i]);bad+=not ok;print(x['group'],'R in another row: KL 0 at',s.stop-s.start,'tokens, log p, first choice, stored codes the same:','PASS' if ok else 'FAIL')
    for t,D,A in(('k','joint144.py',('R','K','JS','JK')),('i','joint148.py',('JI','JK')),('l','joint152.py',('JL','JK')),('s','joint138.py',('S',)),('c','ref144.py',('JC','R'))):
        try: Q=dict(np.load(E+f's157{t}.jsonl.j107.npz').items());y=dict(np.load(E+f's157{t}.jsonl.r157.npz').items())
        except FileNotFoundError as e: bad+=1;print(D,'missing FAIL',e.filename);continue
        for a in A:
            for r,x in enumerate(X):
                if x['meta']['arm']!=a: continue
                p=len(x['prompt_ids']);e=p+x['n_end']-1;s=slice(p-1,e);c=slice(p+1,e+1);n=blk(e);assert Q['rids'][r]==x['rid'];o={}
                for k in('lp','lp1','top1','te'): v=y[k][r,s]!=z[k][r,s];o[k]='same' if not v.any() else f'differs from {p-1+int(v.argmax())}, by at most {np.abs(y[k][r,s]-z[k][r,s]).max():.2e}'
                for k,i in(('state codes',0),('KV blocks',1)): v=y['crc'][r,:,i]!=z['crc'][r,:,i];o[k]=f'same at all {n} blocks' if not v.any() and (z['crc'][r,1:n+1,i]!=0).all() else f'differs from block {int(v.argmax())}'
                g=OVER if t=='c' and a=='R' else 0;o['bytes']='same' if (Q['ledger'][r,c]+g==q['ledger'][r,c]).all() else 'differs';o['n2']='same' if (Q['n2'][r,c]==q['n2'][r,c]).all() else 'differs'
                if t!='s': o['widths']='same' if (Q['pw'][r,c]==q['pw'][r,c]).all() else 'differs'
                if t in 'kil' and a!='R' : o['conversion']='same' if Q['state'][r]==q['state'][r] else 'differs'
                ok=all(v.startswith('same') for v in o.values());bad+=not ok;print(f'{a} here = {D}, {x["group"]}, {e-p+1} tokens:',o if not ok else 'log p, first choice, log-odds of </think>, stored codes, bytes, widths the same','PASS' if ok else 'FAIL')
    sys.exit(bool(bad))
if __name__=='__main__':
    w,*v=sys.argv[1:]
    if w=='check':
        bad=0
        for n in v:
            try: check(n)
            except (AssertionError,FileNotFoundError) as e: print(n,'FAIL',e);bad=1
        sys.exit(bad)
    dict(spec=spec,ledger=ledger,same=same)[w]()
