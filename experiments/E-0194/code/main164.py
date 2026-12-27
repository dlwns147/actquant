"""main164.py: step 164, main specs with answers the model writes, KV units (one KV head's K or V) and state heads going down by a table a prompt; driver joint164.py
  CLASS a = N4 (5,120 written tokens, 8 parts of 50; of bd44aJK) | b = N8 (12,288 written tokens, 8 parts of 50, items, seeds, order, caps of bd49bJA) | c = N16 (24,576; 16 parts of 25; of bd44cJK)
  plans CLASS [--price F] [--out DIR] [--tl S] [--jobs N] [--timed] [--kk X]      (numpy, scipy; not on the login node) solve164.one() for every class of prompts with the same finished blocks at both ends and the same cap, at the median length -> DIR/plan164_CLASS.json
  plans CLASS --mid [--out DIR] [--jobs N]   the same from solve164m.one(): head stages 8 > 6 > 4 > last -> plan164m_CLASS.json, names exact_m, greedy_m, SL_m .. (_L: 8 > last alone); one go takes names of one file
  plansr CLASS [--price refit164.npz] [--out DIR] [--jobs N]   THE MAIN RUN: solve164r.py with the refitted price, model mem -> plan164r_CLASS.json, names greedy (arm G: when the cap is reached, the unit with the least damage a byte freed at the present token count), four, SL, JKu, JK, fixed4224, fixed8192
  go CLASS ARM=PLAN .. [--refit] [--out DIR]     specs bd64<class><ARM>_NN. ARM = one capital letter, PLAN = a name of the plan file (exact, greedy, fixed, SL, KVO, JKu, VK, ..; --refit: of plan164r) or HAND = arm JKA (all blocks, state once) by table.
        Every table: bytes by mk164.uwalk never over the cap at any token up to the limit; a spec on file with other content is not written over
  end CLASS ARM | grade CLASS ARM      end rule: texts that ended inside the thinking -> e35_d64..; grading (container, CPU) -> results/pu_d64.._{math,zebra}.jsonl, class c also pu24_.. (score24.py). Prints no score
  Tables may lower state heads by stages: {"m": [[6 | 4, [x ..]] ..], "s": [[x ..] ..], "l": [..]} (mk164m.py); such a spec has head 'mid' and runs on joint164m.py, all others on joint164.py
  check SPEC..                          mk164's units + bytes, widths, heads at every token, never over the cap; extra loss of every head
MAIN RUN, arm G = greedy of plansr (price p164h, refit164.npz 366400ee7a4e399f, model mem). What the order looks like, written tokens after the prompt, most frequent class of prompts (N4 / N8 / N16: prompt 703 / 73 / 80 tokens):
    the first state head goes when the cap is reached, 1,601 / 5,815 / 12,336; the median head 3,009 / 9,783 / 22,832; the last one 5,057 / 12,215 / 24,496, a few steps before the limit. 3 of the 758 heads that could go down never do (.35 % of the bytes); 10 more are 8 bit in A2 itself
    KV 4 > 3 starts at the same time as the state (V first): median head V 2,113 / 6,583 / 13,744, K 2,497 / 7,223 / 14,960, the last 3,137 / 8,375 / 17,456; 3 > 2 starts 384 to 896 tokens after the first cut, median V 3,521 / 9,079 / 18,672, K 4,033 / 10,103 / 20,720; at the limit every KV head is at 2 bit
    so all three run side by side: 380 / 278 / 231 heads are gone before the last 4 > 3, 172 / 129 / 102 before the first 3 > 2; the cheap heads lead, the dear ones are kept to the end
    FORECAST over G, mean over the 400 rows (nats a text, floor apart, G = 2.60 / 3.24 / 3.13): state last (best timing) +121 / +43 / +19 %; order of JK (KV to 3, state, KV to 2) taken unit by unit +108 / +214 / +357 %, in whole memories +469 / +608 / +803 % (the JK on file lowers KV block by block: not priced)
    ONE FIXED RANKING, price a byte read once at 4,224 tokens: +0 / +5 / +12 %; at 8,192: +3 / +0.3 / +3 %. So by this forecast nearly all of the gain is the joint price of single units, little is its change with time; no accuracy forecast, constants fitted post hoc, fresh164 is the test
  QUEUES (refill162c.py through run162c.sh, driver joint164): q64<class>G0, q64<class>G1 = 200 rows each (seed 1, seed 2), q64cGp0 = q64cG0 on the packed store for its peak memory, never split into the parts; gr164.sh = split, end rule, grade; readmain164.py reads
  test                                  synthetic plans, both classes, nothing written to the specs folder"""
import json,os,sys,glob,statistics
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.append(HERE)
import as161
as161.P['mk159']+=[("and (q['n2'][r,c]==w[:,2]).all()","and (q['n2'][r,c]==(np.array([blk(k) for k in range(p+1,la+1)])*w[:,2] if len(v[0])>3 else w[:,2])).all()",1)]
import mk164m as MM;M4=MM.M4
M9=as161.load('mk159');M8=M4.M8;Z,M,K,R,E,rd,blk,HEAD=M8.Z,M8.Z.M,M8.Z.K,M8.Z.R,M8.E,M8.rd,M8.blk,as161.HEAD
CL=dict(a=('N4',5120,8,50,'bd44aJK'),b=('N8',12288,8,50,'bd49bJA'),c=('N16',24576,16,25,'bd44cJK'));files=lambda a:sorted(glob.glob(R+f'bd64{a}_[0-9][0-9].json'))
def base(c):
    k,h,n,m,f=CL[c];o={}
    for i in range(n):
        d=rd(f'{f}_{i:02d}');assert len(d['rows'])==m
        for x in d['rows']: assert x['meta']['M']==M.cap(len(x['prompt_ids']),h) and x['n_end']==h and not x['hist'] and x['meta']['j']=='HjK'
        o[f'{i:02d}']=d['rows']
    assert len({x['rid'] for r in o.values() for x in r})==400;return o
key=lambda x:(blk(len(x['prompt_ids'])),blk(len(x['prompt_ids'])+x['n_end']),x['meta']['M'])
def groups(c):
    G={}
    for r in base(c).values():
        for x in r: G.setdefault(key(x),[]).append(len(x['prompt_ids']))
    return G
def plans(c,f,out,tl,jobs,timed,kk):
    import solve164 as S,multiprocessing as mp,hashlib;G=groups(c);J=[(k,statistics.median_low(sorted(v))) for k,v in sorted(G.items())];o=[]
    with mp.get_context('fork').Pool(jobs) as q:
        for (k,p),(t,r) in zip(J,q.imap(S.one,[(f,CL[c][0],p,0.,kk,tl,timed) for _,p in J],1)): print(f'{len(G[k])} texts, blocks {k[0]} -> {k[1]}:',t,flush=True);assert r and r['cap']==k[2],(k,r and r['cap']);o.append(dict(key=list(k),p=p,tab=r['tab'],cost=r['cost'],gap={a:v['gap'] for a,v in r['info'].items()}))
    n=os.path.join(out,f'plan164_{c}.json');json.dump(dict(price=hashlib.sha256(open(f,'rb').read()).hexdigest()[:16],file=f,timed=timed,kk=kk,plans=o),open(n+'.new','w'),default=float);os.replace(n+'.new',n);print(n,len(o),'plans')
def plansm(c,out,jobs):
    """solve164m.one(): with middle widths (NAME_m) and with 8 > last alone (NAME_L), its own price files"""
    import solve164m as S,multiprocessing as mp,hashlib;G=groups(c);J=[(k,statistics.median_low(sorted(v))) for k,v in sorted(G.items())];o=[];src=S.load()[3]
    with mp.get_context('fork').Pool(jobs) as q:
        for (k,p),(t,r) in zip(J,q.imap(S.one,[(CL[c][0],p,0.) for _,p in J],1)): print(f'{len(G[k])} texts, blocks {k[0]} -> {k[1]}:',t,flush=True);o.append(dict(key=list(k),p=p,tab={f"{x['plan']}_{x['kind']}":x['tab'] for x in r},cost={f"{x['plan']}_{x['kind']}":x['cost'] for x in r}));assert 'exact_m' in o[-1]['tab'],k
    n=os.path.join(out,f'plan164m_{c}.json');json.dump(dict(price=str(src)+' '+hashlib.sha256(open(S.P4.OUT,'rb').read()).hexdigest()[:16],plans=o),open(n+'.new','w'),default=float);os.replace(n+'.new',n);print(n,len(o),'plans')
def oner(a):
    """refitted price: G and its rivals for one class of prompts; every table walked with the solver's own count"""
    import numpy as np,solve164r as S,solve164 as S4;f,k,p=a;P=S.RF.load(f);c,w,M_,H=S.case(P,k,p,'mem');q=S.ratio(c,int(np.argmin(abs(c.n-4224))));u=q/q.max();o=dict(greedy=S4.greedy(c),four=S.four(c),SL=S4.last(c)[0],JKu=S4.greedy(c,u+np.r_[np.full(c.S,2.),np.zeros(64),np.full(64,4.)]),JK=S4.stages(c,'3s2'),fixed4224=S4.greedy(c,q),fixed8192=S4.greedy(c,S.ratio(c,int(np.argmin(abs(c.n-8192))))));T={n:c.table(t) for n,t in o.items()}
    for n in T: assert (S4.walk(T[n],p,p+H,w)[0]<=M_).all(),n
    t=o['greedy'];at=lambda v:[int(c.n[x]-p) if x<c.K else None for x in np.sort(v)[[0,len(v)//4,len(v)//2,3*len(v)//4,-1]]];h=t[:c.S];a_,b_=t[c.a],t[c.b]
    return dict(p=p,cap=M_,tab=T,cost={n:c.cost(x) for n,x in o.items()},parts=c.cost(t,True),order=dict(heads=at(h),K43=at(a_[:32]),V43=at(a_[32:]),K32=at(b_[:32]),V32=at(b_[32:]),never=768-int((h<c.K).sum()),by_plan=768-c.S,bytes_left=float(c.B[h==c.K].sum()/c.B.sum()),end={r:[int(((b_[i:i+32]==c.K)&(a_[i:i+32]==c.K)).sum()),int(((a_[i:i+32]<c.K)&(b_[i:i+32]==c.K)).sum()),int((b_[i:i+32]<c.K).sum())] for r,i in(('K',0),('V',32))}))
def plansr(c,f,out,jobs):
    import multiprocessing as mp,hashlib,time;t0=time.time();G=groups(c);J=[(k,statistics.median_low(sorted(v))) for k,v in sorted(G.items())];o=[];N=sum(map(len,G.values()));assert N==400
    with mp.get_context('fork').Pool(jobs) as q:
        for (k,p),r in zip(J,q.imap(oner,[(f,CL[c][0],p) for _,p in J],1)): assert r['cap']==k[2];o.append(dict(key=list(k),n=len(G[k]),**r))
    n=os.path.join(out,f'plan164r_{c}.json');json.dump(dict(price=hashlib.sha256(open(f,'rb').read()).hexdigest()[:16],file=f,model='mem',plans=o),open(n+'.new','w'),default=float);os.replace(n+'.new',n);m={a:sum(x['n']*x['cost'][a] for x in o)/N for a in o[0]['cost']};print(CL[c][0],len(o),'classes of prompts,',N,'rows; forecast nats a text, mean over the rows:',{a:round(v,2) for a,v in m.items()},'; over greedy, %:',{a:round(100*(v/m['greedy']-1),1) for a,v in m.items()})
    x=max(o,key=lambda x:x['n']);print('  largest class,',x['n'],'rows, prompt',x['p'],': written tokens of the first, 25 %, median, 75 %, last unit',x['order'],'state, 4>3, 3>2 nats',[round(v,2) for v in x['parts']]);print(f'  {n}, {time.time()-t0:.0f} s')
def table(T,p0,p): return [[p if n==p0 else n,e] for n,e in T]      # entries at the prompt's end stay there; all others are at multiples of 128 and hold for every prompt with the same number of blocks
def go(c,arms,out,PF=None,kind=''):
    B=base(c);h=CL[c][1];D=PF or (json.load(open(os.path.join(out,f'plan164{kind or "m" if kind or any(v[-2:] in("_m","_L") for _,v in arms) else ""}_{c}.json'))) if any(v!='HAND' for _,v in arms) else dict(plans=[]));Q={tuple(q['key']):q for q in D['plans']}
    for a,pl in arms:
        assert len(a)==1 and a.isupper();n=0;S={};fst=[];mid=any('m' in e for q in Q.values() for _,e in q['tab'].get(pl,[]))
        for i,r in B.items():
            o=[]
            for x in r:
                p=len(x['prompt_ids']);m=x['meta']['M'];T=M9.jkt(p,h,m) if pl=='HAND' else table(Q[key(x)]['tab'][pl],Q[key(x)]['p'],p);F=MM.walk({k:e for k,e in T},p,p+h);assert max(v[1] for v in F.values())<=m,(x['rid'],pl,'over the cap');fst.append(T[0][0]-p)
                o.append(dict(x,rid=f"{x['group']}_64{c}{a}{x['rid'][-1]}",meta=dict(x['meta'],label='step164',plan='A2',arm=f'd64{c}{a}',j='Tab',res='A2F',gate=1,tab=T,by=pl,price=D.get('price'))))
            s=json.dumps(dict(MM.head() if mid else HEAD,rows=o));f=os.path.join(out,f'bd64{c}{a}_{i}.json');assert not os.path.exists(f) or open(f).read()==s,(f,'is on file with other content');S[f]=s;n+=len(o)
        if PF is None: [open(f,'w').write(s) for f,s in S.items()]
        print(f'bd64{c}{a}_00..{len(S)-1:02d} = {pl}: {n} rows; every table to the limit, never over the cap; first lowering, written tokens, median {sorted(fst)[len(fst)//2]} [{min(fst)}, {max(fst)}]'+('' if PF is None else ' (not written)'))
def checkmid(n):
    """specs with middle widths (joint164m.py): bytes, widths, tokens of every head in every store"""
    import numpy as np;d=rd(n);f=E+(n[1:] if n[0]=='b' else n)+'.jsonl';q=np.load(f+'.j107.npz');q={k:q[k] for k in('ledger','pw','last','M','plen','rids')};z=np.load(f+'.s159.npz');A=z['arr'];wid=[int(w) for w in z['wid']];t=hd=0;assert z['bits'][:,1].ravel().tolist()==M8.W2 and wid==[6,4] and all(z['use'][k].ravel().astype(int).tolist()==[int(v) for v in MM.B9.USE[w]] for k,w in enumerate(wid)) and q['rids'].tolist()==[x['rid'] for x in d['rows']]
    for r,x in enumerate(d['rows']):
        p=len(x['prompt_ids']);la=int(q['last'][r]);m=x['meta']['M'];assert q['plen'][r]==p and q['M'][r]==m and p<la<=p+x['n_end'];T=M8.table(x) if 'tab' in x['meta'] else {};F=MM.walk({k:e for k,e in T.items() if k<=la},p,la);v=[F[k] for k in range(p+1,la+1)];c=slice(p+1,la+1);b=np.array([a[1] for a in v]);assert (q['ledger'][r,c]==b).all() and b.max()<=m,(x['rid'],'bytes are not the formula, or over the cap');assert (q['pw'][r,c,:3]==np.array([a[0] for a in v])).all(),(x['rid'],'KV widths');w=np.full((1+len(wid),768),-1)
        for k,e in T.items():
            for y,s in MM.moves(e) if k<=la else (): w[0 if s is None else 1+wid.index(s),y]=k
        assert (A[1:,r].reshape(1+len(wid),-1)==w).all(),(x['rid'],'a head did not move at its token');t+=len(v);hd+=int((w>=0).sum())
    print(n,f'bytes and widths = the table at all {t} row-tokens, never over the cap; {hd} moves of single heads (6, 4, last) at their token and no other PASS')
def check(n,lost=True):
    import numpy as np;d=rd(n);mid=bool(d.get('mid'));checkmid(n) if mid else M9.check(n)
    if any(M4.unit(M8.table(x)) for x in d['rows'] if 'tab' in x['meta']):
        q=np.load(E+(n[1:] if n[0]=='b' else n)+'.jsonl.u164.npz')['at'];la=np.load(E+(n[1:] if n[0]=='b' else n)+'.jsonl.j107.npz')['last'];c=0
        for r,x in enumerate(d['rows']):
            if 'tab' not in x['meta']: continue
            w=np.full((64,2),-1);u=[4]*64
            for m,e in sorted(M8.table(x).items()):
                for a,l,h,v in e.get('l',[]) if m<=la[r] else ():
                    i=M4.num(a,l,h);w[i,3-v if v==3 else slice(3-u[i]+1,2)]=m;u[i]=v
            assert (q[r]==w).all(),(x['rid'],'a KV unit went down at another token');c+=int((w>=0).sum())
        print(n,c,'cuts of KV units at their token and no other PASS')
    lost and (MM.loss if mid else as161.loss)(n)
def end(a):
    o=[];N=0;TE=K.K7.TE;S=files(a);assert len(S)==CL[a[0]][2],(a,len(S))
    for f in S:
        n=os.path.basename(f)[1:-5];d=json.load(open(f));open(E+n+'.jsonl.info.json');X={x['rid']:x for x in d['rows']};G={r['rid']:r for r in K.K7.slim(E+n+'.jsonl')};assert set(G)==set(X)
        for g,x in X.items():
            h=list(G[g]['gen']);N+=1;assert G[g]['stopped'] or len(h)==x['n_end']
            if not G[g]['stopped'] or TE in h: continue
            assert h[-1] in(248046,248044);h[-1]=TE;x.update(rid=x['rid']+'e',hist=h,t_b=len(h));o.append(x)
    assert N==400,N;print(a,len(o),'of',N,'ended inside the thinking')
    if o: json.dump(dict({k:v for k,v in d.items() if k!='rows'},rows=o),open(R+f'e35_d64{a}.json','w'))
def grade(a):
    f=os.path.join(HERE,'grade140.py');s=open(f).read()
    for x,y in(("sorted(glob.glob(R+f'bd40{a}_[0-9][0-9].json'))","M.files(a)"),("N='d40'+a","N='d64'+a"),("M.check(dict(np.load(E+n+'.jsonl.j107.npz').items()),d)","M.check('b'+n)")): assert s.count(x)==1,x;s=s.replace(x,y)
    s=s.replace('mk140.py end','main164.py end').replace('run140.sh','run164.sh');assert len(files(a))==CL[a[0]][2];M.check=check;M.files=files;sys.argv=['grade140.py',a];sys.modules['mk140']=M;exec(compile(s,'grade140.py','exec'),dict(__name__='__main__',__file__=f))
    if a[0]=='c': sys.argv=['score24.py','d64'+a];g=os.path.join(HERE,'score24.py');exec(compile(open(g).read(),g,'exec'),dict(__name__='__main__',__file__=g))
def test():
    import random
    for c in 'abc':
        P=[]
        for k,v in sorted(groups(c).items()):      # units in random order, one at a time as the cap asks; own ledger here
            p=statistics.median_low(sorted(v));r=random.Random(p);h=CL[c][1];U=list(range(64));r.shuffle(U);q=[('l',M4.ev(u,w)) for w in(3,2) for u in U];H=M8.ALL[:];r.shuffle(H);s=[('s',H[i::48]) for i in range(48)];o=[]
            while q or s: o.append(q.pop(0) if q and (not s or r.random()<.7) else s.pop(0))
            T={p:dict(s=[o.pop(next(i for i,z in enumerate(o) if z[0]=='s'))[1]])};w={u:4 for u in range(64)};st=M4.UB-sum(M4.FREE[x] for x in T[p]['s'][0])
            for n in M8.tokens(p,p+h):
                while st+M4.WIN+blk(n)*sum(M4.UB4[w[u]][u] for u in w)>k[2]:
                    a,b=o.pop(0);T.setdefault(n,{}).setdefault(a,[]).append(b)
                    if a=='l': w[M4.num(*b[:3])]=b[3]
                    else: st-=sum(M4.FREE[x] for x in b)
            P.append(dict(key=list(k),p=p,tab=dict(exact=M8.js(T))))
        go(c,[('X','exact'),('H','HAND')],'/nonexistent',dict(plans=P))
if __name__=='__main__':
    sys.modules['main164']=sys.modules['__main__'];w,*v=sys.argv[1:];g=lambda k,d:v[v.index(k)+1] if k in v else d
    if w=='check':
        bad=0
        for n in v:
            try: check(n)
            except (AssertionError,FileNotFoundError) as e: print(n,'CHECK FAIL',str(e)[:600]);bad=1
        sys.exit(bad)
    if w=='plans' and '--mid' in v: plansm(v[0],g('--out',R),int(g('--jobs',8)))
    elif w=='plans': plans(v[0],g('--price',os.path.join(HERE,'price164.npz')),g('--out',R),float(g('--tl',200)),int(g('--jobs',8)),'--timed' in v,float(g('--kk',1)))
    elif w=='plansr': plansr(v[0],g('--price',os.path.join(HERE,'refit164.npz')),g('--out',R),int(g('--jobs',8)))
    elif w=='go': go(v[0],[x.split('=') for x in v[1:] if '=' in x],g('--out',R),kind='r' if '--refit' in v else '')
    elif w in('end','grade'): globals()[w](v[0]+v[1])
    else: test()
