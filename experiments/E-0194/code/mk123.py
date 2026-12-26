"""mk123.py go|end|force|check ARM... | derive E7 | smoke | prefix | scheck | same: specs of step 123 for joint123.py (KV cap 48,000,000 B that binds). Items, order, seeds, batches = the seven specs bd15AL_{00..06}; plans and constants = step 115's AL and BL
  D7 HX1017 LzD 48 MB | D8 G8 (8,544,352 B) LzD 48 MB | DX exact state, D7's KV schedule | XL exact state, AL's KV schedule (LzO, 60,245,344 B) | E7 HX1017 LzO 48 MB, ends early
DX, XL: FP32 state, ledger and schedule charge 'ledger_state' 6,997,856 B, so they are over the cap (spec 'real_state', log, OUT.j107.npz 'real').
E7: LzO at 48 MB holds 54 blocks, 7,167 cached tokens = NM. n_end = NM - prompt; thinking may run to T0 = n_end - 800 (step 115's 8,192 - 800 = 7,392 with the end moved): there it gets </think> + the opened answer. NO GPU RUN OF ITS OWN FOR THE NATURAL TEXT: up to 7,167 cached tokens LzD = LzO in every step
  (first drop at 7,168), so its text is D7's, cut: at T0 where the thinking is still open there, else at n_end. derive E7 writes d23E7_KK.jsonl and e35_d23E7 from D7's outputs, after checking D7's ledger against LzO's formula and that nothing was dropped so far. Only d123_E7_i (forced answers) is run.
bd23ARM_{k:02d}, end -> e35_d23ARM, force -> d123_ARM_i (the whole text is replayed under the arm's own rule, so its dropped blocks are the same at the same token)
smoke: s123 (joint123.py, 6 rows of one text), s123b (twins on joint115b.py), s123n (exact state on dyn106.py)   prefix: s123f, s123x (row 2, row 5, first tokens forced; s123x is a batch of exact rows only, as in DX and XL)"""
import json,sys,os,glob
import mk115b as B
Q,R,E,CAP,TE,X,M,WIN,B3,B2,blk,rd=B.Q,B.R,B.E,B.CAP,B.TE,B.X,B.M,B.WIN,B.B3,B.B2,B.blk,B.rd;assert (CAP,M,B.T0,B2)==(8192,60245344,7392,598016)
NR,M48,PB,ANS=64,48_000_000,6997856,800;H,G=('HX1017','HX1017_u2',PB),('G8','P110_G8',8544352);REAL=dict(FP16=25165824,FP32=50331648,run='FP32')
PL=dict(D7=(*H,'LzD',M48,0),D8=(*G,'LzD',M48,0),DX=(*H,'LzD',M48,1),E7=(*H,'LzO',M48,0),XL=(*H,'LzO',M,1))      # plan, constants, state bytes charged, rule, cap, exact state
hold=lambda pb,m:(m-pb-WIN)//B2      # blocks that fit at 2 bit
NM=128*hold(PB,M48)+255;end_of=lambda a,p:NM-p if a=='E7' else CAP;t0_of=lambda a,p:end_of(a,p)-ANS
def sim(j,pb,p,end,M):
    """{n: (0, 2-bit blocks stored, bytes, dropped blocks)} for n = p + 1 .. end cached tokens, None where nothing fits; closed formula, apart from joint123.Row; SPs and LzO by mk115b.sim"""
    if j!='LzD': return {n:v and (*v,0) for n,v in B.sim(j,pb,p,end,M).items()}
    o={};C=hold(pb,M);np=-(-p//128)
    for n in range(p+1,end+1):
        t=blk(n);d=max(0,t-C);k=min(t,max(0,-((M-pb-WIN-B3*t)//(B3-B2)))) if t>blk(p) else 0;b=pb+WIN+B3*(t-k)+B2*(k-d);o[n]=(0,k-d,b,d) if b<=M and (d==0 or np+d<t) else None
    return o
def check(q,rows,pb,cut=None):
    o=[]
    for r,x in enumerate(rows):
        m=x['meta'];p=len(x['prompt_ids']);la=int(q['last'][r]) if cut is None else min(int(q['last'][r]),cut[r]);F=sim(m['j'],pb,p,la,m['M']);assert la>p and None not in F.values(),(x['rid'],'does not fit')
        for n in range(p+1,la+1): assert q['ledger'][r,n]==F[n][2]<=m['M'] and q['n2'][r,n]==F[n][1] and q['nd'][r,n]==F[n][3],(x['rid'],n,int(q['ledger'][r,n]),int(q['n2'][r,n]),int(q['nd'][r,n]),F[n])
        fd=next((n for n in F if F[n][3]),-1);assert bool(q['exact'][r])==bool(m.get('x')) and (cut is not None or int(q['fdrop'][r])==fd),x['rid'];o.append(f'{x["rid"]}: prompt {p}, {la-p} tokens, first 2-bit block at {next((n for n in F if F[n][1]),-1)}, first drop at {fd}, at the end {F[la][1]} blocks at 2 bit, {F[la][3]} dropped of {blk(la)}, largest ledger {max(v[2] for v in F.values())} of {m["M"]}'+(f', exact state: really {int(q["real"][r])}' if m.get('x') else ''))
    return '\n  '.join(['ledger, 2-bit and dropped blocks equal the formula at every token']+o)
def out(a,n,rows,**k): json.dump(dict(plan=PL[a][0],cmp=PL[a][1],mode='gen',pb=PL[a][2],kv2='signed',cvt='slope',**(dict(state='exact',ledger_state=PL[a][2],real_state=REAL) if PL[a][5] else {}),**k,rows=rows),open(R+n+'.json','w'));print(n,len(rows),'rows')
def parts(a): return sorted(os.path.basename(f)[:-5] for f in glob.glob(R+f'bd23{a}_[0-9][0-9].json'))
done=lambda n:os.path.exists(E+n+'.jsonl.info.json')
def nat(a):
    P=parts(a);assert len(P)==7 and all(done(n[1:]) for n in P),(a,'natural texts not complete',[n for n in P if not done(n[1:])])
    for n in P:
        S={x['group']:x for x in rd(n)['rows']};g={r['group']:r for r in Q.slim(E+n[1:]+'.jsonl')};assert set(g)==set(S),n
        for k in S: yield S[k],g[k]
early=lambda r:r['stopped'] and TE not in r['gen']      # ended inside the thinking
med=lambda v:sorted(v)[len(v)//2]
def go(a):
    P=[rd(f'bd15AL_{k:02d}') for k in range(7)];n=[x for d in P for x in d['rows']];assert len(n)==410==len({x['group'] for x in n}) and all((d['plan'],d['cmp'],d['pb'])==H for d in P) and all(x['n_end']==CAP and x['sched']==[[1,['rsr']]] and not x['hist'] and x['meta']['M']==M and x['meta']['j']=='LzO' for x in n)
    _,_,pb,j,m,ex=PL[a];S=[]
    for k,d in enumerate(P):
        o=[]
        for x in d['rows']:
            p=len(x['prompt_ids']);e=end_of(a,p);F=sim(j,pb,p,p+e,m);assert e>ANS and None not in F.values(),(x['group'],'does not fit');S.append((x['meta']['task'],p,F,e));o.append(dict(x,rid=x['group']+'_'+a,sched=[[1,['exact' if ex else 'rsr']]],n_end=e,meta=dict(x['meta'],arm='d23'+a,j=j,M=m,last=p+e,**({'x':1} if ex else {}))))
        out(a,f'bd23{a}_{k:02d}',o)
    print(a,len(S),'items fit; largest ledger',max(v[2] for s in S for v in s[2].values()),'of',m,f'; blocks that fit at 2 bit {hold(pb,m)}')
    for t in('all','math','zebra'):
        s=[x for x in S if t in('all',x[0])]
        if j=='LzD': D=[max(v[3] for v in F.values()) for _,_,F,_ in s];f=[next(n for n in F if F[n][3])-p for _,p,F,_ in s if F[p+CAP][3]];print(f'  {t}: {len(s)} texts, a drop by 8,192 tokens {sum(d>0 for d in D)}; dropped blocks median {med(D)} [{min(D)}, {max(D)}]; first drop after {med(f)} [{min(f)}, {max(f)}] generated tokens; by the enforced end (7,392) {sum(F[p+7392][3]>0 for _,p,F,_ in s)} texts, median {med([F[p+7392][3] for _,p,F,_ in s])}')
        if a=='E7': e=[x[3] for x in s];print(f'  {t}: {len(s)} texts, last token of the answer {med(e)} [{min(e)}, {max(e)}], thinking closed by force at {med(e)-ANS} [{min(e)-ANS}, {max(e)-ANS}] generated tokens')
def npz(n):
    import numpy as np;return {k:v for k,v in np.load(E+n+'.jsonl.j107.npz').items()}
def derive():
    """E7's natural texts and end-rule texts = D7's, cut"""
    W=lambda n,o,src:(open(E+n+'.jsonl','w').writelines(json.dumps(r)+'\n' for r in o),json.dump(dict(derived=src,rows=len(o)),open(E+n+'.jsonl.info.json','w')),print(n,len(o),'texts, cut from',src))
    def cut(r,x,e,arm): g=r['gen'][:e];st=bool(r['stopped'] and len(r['gen'])<=e);d={k:v for k,v in r.items() if k not in('stopped','meta')};return dict(d,rid=arm,n_end=x['n_end'],gen=g,st=[],stopped=st,meta=x['meta'])
    list(nat('D7'));L=[];nx=0;V=[]
    for n in parts('E7'):
        S=rd(n)['rows'];b=n.replace('E7','D7');D=rd(b)['rows'];assert [(x['group'],x['seed'],x['prompt_ids']) for x in S]==[(x['group'],x['seed'],x['prompt_ids']) for x in D];q=npz(b[1:]);check(q,S,PB,[NM]*len(S));g={r['group']:r for r in Q.slim(E+b[1:]+'.jsonl')};o=[]
        for x in S:
            r=g[x['group']];p=len(x['prompt_ids']);t0=t0_of('E7',p);think=TE not in r['gen'][:t0];c=cut(r,x,t0 if think else x['n_end'],x['rid']);assert p+len(c['gen'])<=NM;o.append(c);nx+=think and not c['stopped']
            if early(c): L.append((x,c))
        V.append((n[1:],o,b[1:]))
    print('E7: thinking still open at its end in',nx,'texts; ended inside the thinking before it',len(L));y=[];s=[]
    if L: assert done('e35_d23D7'),'e35_d23D7 is not complete';Z={r['group']:r for r in Q.slim(E+'e35_d23D7.jsonl')};q=npz('e35_d23D7');I=rd('e35_d23D7')['rows']
    for x,c in L:
        h=c['gen'][:-1]+[TE];z=Z[x['group']];assert z['gen'][:len(h)]==h;x=dict(x,rid=x['group']+'_E7e',hist=h,t_b=len(h));i=next(i for i,u in enumerate(I) if u['group']==x['group']);check({k:v[i:i+1] for k,v in q.items() if k in('last','ledger','n2','nd','exact','fdrop','real')},[x],PB,[NM]);s.append(x);y.append(cut(z,x,x['n_end'],x['rid']))
    if s: assert len(s)<=NR;out('E7','e35_d23E7',s);W('e35_d23E7',y,'e35_d23D7')
    for v in V: W(*v)      # last: chain123.sh takes part 06 as the sign that all is written
def end(a):
    o=[]
    for x,r in nat(a):
        h=list(r['gen']);assert r['stopped'] or len(h)==CAP
        if not early(r): continue
        assert h[-1] in(248046,248044);h[-1]=TE;x.update(rid=x['group']+'_'+a+'e',hist=h,t_b=len(h),after='free');o.append(x)
    assert len(o)<=NR;print(a,len(o),'ended inside the thinking');o and out(a,f'e35_d23{a}',o)
def force(a):
    from transformers import AutoTokenizer
    T=AutoTokenizer.from_pretrained(Q.A+'models/q35_4b_w4awqclipstd_bf16');o=[];tail=lambda m:[TE]+T.encode('\n\n{\n    "reasoning": "As worked out above.",\n    "solution": {\n        "House 1": {\n            "'+m['gold']['header'][1]+'": "',add_special_tokens=False)
    for x,r in nat(a):
        g=r['gen'];p=len(x['prompt_ids']);T0=t0_of(a,p);assert r['seed']==x['seed']
        if TE in g[:T0] or r['stopped'] and len(g)<=T0: continue      # an end token exactly at T0 is an end, not open thinking
        assert len(g)>=T0;z=x['meta']['task']=='zebra';h=g[:T0]+(tail(x['meta']) if z else X);x.update(rid=x['group']+'@d23'+a,hist=h,t_b=len(h),n_end=T0+ANS if z else len(h)+64,after='free');x['meta'].update(t0=T0,arm85='d23'+a);assert None not in sim(x['meta']['j'],PL[a][2],p,p+x['n_end'],x['meta']['M']).values();o.append(x)
    N=-(-len(o)//NR);print(a,'forced',len(o));[out(a,f'd123_{a}_{i}',o[i::N]) for i in range(N)]
def chk(a):
    for n in ([] if a=='E7' else parts(a)+[f'e35_d23{a}']*os.path.exists(R+f'e35_d23{a}.json'))+sorted(os.path.basename(f)[:-5] for f in glob.glob(R+f'd123_{a}_[0-9]*.json')):
        f=n[1:] if n[0]=='b' else n
        if n[0]!='b' and not done(f): print(n,'not run yet');continue
        q=npz(f);check(q,rd(n)['rows'],PL[a][2]);print(n,'ledger, 2-bit and dropped blocks equal the formula at every token PASS; dropped blocks at the end, median',med([int(q['nd'][i,l]) for i,l in enumerate(q['last'])]))
# ---------------------------------------------------------------- smoke
def smoke():
    G=min((r for k in range(8) for r in Q.slim(E+f'HC_{k:02d}.jsonl') if 640<len(r['prompt_ids'])<900 and len(r['gen'])>4000),key=lambda r:r['group']);s=next(x for x in B.items('GS') if x['group']==G['group']);p=len(s['prompt_ids']);assert G['prompt_ids']==s['prompt_ids'];h=G['gen'][:3300];F=Q.FAR
    cap=lambda c:PB+WIN+c*B2+300000;c2,c4=blk(p)+7,blk(p)+12;last=128*c2+255-p;print('text',s['group'],'prompt',p,'; first drop in rows 2, 5 after',last+1,'tokens, in row 4 after',128*c4+256-p)
    g=lambda i,j,m,n,h=(),x=0:dict(s,rid=f'{i}_{j}'+'x'*x,sched=[[1,['exact' if x else 'rsr']]],hist=list(h),t_b=max(1,len(h)),after='free',n_end=n,meta=dict({k:v for k,v in s['meta'].items() if k not in('sw','kv')},arm='s'+j,j=j,M=m,last=p+n,**({'x':1} if x else {})))
    S=[g(0,'LzD',F,1200),g(1,'LzO',F,1200),g(2,'LzD',cap(c2),1500),g(3,'LzO',cap(c2),last),g(4,'LzD',cap(c4),3400,h),g(5,'LzD',cap(c2),1500,(),1)];V=[sim(x['meta']['j'],PB,p,p+x['n_end'],x['meta']['M']) for x in S];assert all(None not in v.values() for v in V);D=[v[max(v)][3] for v in V];print('dropped blocks at the end, by row',D);assert D[2]>=3 and D[4]>=8 and D[5]==D[2] and D[0]==D[3]==0
    out('D7','s123',S,ledger_state=PB,real_state=REAL);out('D7','s123b',[dict(S[1],rid='b0'),dict(S[3],rid='b1'),*(dict(S[1],rid=f'b{i}') for i in(2,3,4,5))])
    d=lambda i,x:dict(S[5 if x else 1],rid=f'n{i}',n_end=1200,sched=[[1,['exact']],[Q.NEVER,['rsr']]] if x else [[1,['rsr']]],meta=dict(S[1]['meta'],sw=None if x else 0,kv=3,M=F));out('D7','s123n',[d(i,i<5) for i in range(6)])
def prefix():
    S=rd('s123')['rows'];r={x['rid']:x for x in Q.slim(E+'s123.jsonl')};o=[]
    for i in(2,5):
        h=r[S[i]['rid']]['gen'];p=len(S[i]['prompt_ids']);n=min(1300,len(h)-100);assert n>300 and sim('LzD',PB,p,p+n,S[i]['meta']['M'])[p+n][3]>=2,'the text ended before its drops: choose another';o.append(dict(S[i],rid=S[i]['rid']+'_f',hist=h[:n],t_b=n))
    out('D7','s123f',[dict(o[0],rid=o[0]['rid']+str(i)) for i in range(6)]);out('DX','s123x',[dict(o[1],rid=o[1]['rid']+str(i)) for i in range(6)])
def scheck():
    bad=0
    for n in('s123','s123f','s123x'):
        try: print(n,check(npz(n),rd(n)['rows'],PB),'PASS')
        except AssertionError as e: print(n,'against the formula FAIL',e);bad=1
    return bad
def same():
    G=lambda n:(lambda d:[d[x['rid']] for x in rd(n)['rows']])({r['rid']:r for r in map(json.loads,open(E+n+'.jsonl'))});a,b,d,f,e=map(G,('s123','s123b','s123n','s123f','s123x'));q=npz('s123');bad=0;p=len(a[0]['prompt_ids'])
    def whole(s,x,y,m=0):
        nonlocal bad
        n=sum(u!=v for u,v in zip(x['st'],y['st']));ok=x['gen']==y['gen'] and len(x['st'])==len(y['st'])>=len(x['gen'])-1>m and n==0;bad+=not ok;print(f'{s}: tokens equal {x["gen"]==y["gen"]} ({len(x["gen"])}), steps with other log-probabilities (4 decimals) {n} of {len(x["st"])}','PASS' if ok else 'FAIL')
    def until(s,x,y,k):
        """equal in every step t < k (step t reads p + t cached tokens), and not for ever"""
        nonlocal bad
        u,v=x['st'],y['st'];t=next((t for t in range(min(len(u),len(v))) if u[t]!=v[t]),-1);ok=k>0 and min(len(u),len(v))>=k and (t<0 or t>=k);bad+=not ok;print(f'{s}: equal in the first {k} steps; first other step {t}','PASS' if ok else 'FAIL')
    whole('(1) LzD, far cap = LzO of joint115b.py',a[0],b[0],800);whole('(1) the same inside joint123.py',a[0],a[1],800);whole('(1) LzO, small cap = joint115b.py',a[3],b[1],300);whole('(1) LzO, far cap = the deployed driver, KV 3 bit (dyn106.py)',a[1],d[5],800)
    k=int(q['fdrop'][2])-p;until('(2) LzD, small cap = LzO, same cap, to the last token before the first drop (E7 = D7 cut)',a[2],a[3],min(k-1,len(a[3]['st'])));m=len(a[3]['gen']);ok=a[2]['gen'][:m]==a[3]['gen'];bad+=not ok;print(f'    the {m} tokens of the short text = the first of the long one','PASS' if ok else 'FAIL')
    until('(3) exact state = dyn106.py exact, KV 3 bit, before its first 2-bit block',a[5],d[0],int(q['first'][5])-p);ok=q['ledger'][5,p+1:p+500].tolist()==q['ledger'][2,p+1:p+500].tolist();bad+=not ok;print('    its ledger = row 2\'s (state charged at 6,997,856 B)','PASS' if ok else 'FAIL')
    for y in(f[0],e[0]): whole(y['rid']+f', prefix of {y["t_b"]} forced, drops replayed = free run',y,next(x for x in a if y['rid'].startswith(x['rid']+'_f')))
    return bad
if __name__=='__main__':
    cmd,arms=(sys.argv+[''])[1],sys.argv[2:];one=dict(smoke=smoke,prefix=prefix,scheck=scheck,same=same)
    if cmd in one: sys.exit(1 if one[cmd]() else 0)
    assert cmd in('go','end','force','check','derive') and arms and set(arms)<=set(PL) and (cmd!='derive' or arms==['E7']) and (cmd!='end' or 'E7' not in arms),__doc__
    for a in arms: derive() if cmd=='derive' else dict(go=go,end=end,force=force,check=chk)[cmd](a)
