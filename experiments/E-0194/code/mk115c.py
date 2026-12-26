"""mk115c.py go|end|force|check AP | smoke | prefix | scheck | same: = mk115b.py for ONE new arm, the fair static rival: AP = HX1017 + own constants, 6,997,856 B, rule SPl of joint115c.py: the last L attention layers 3-bit KIVI for the whole text, the other 8 - L signed 2 bit from the first token.
L = fit(prompt) = the largest number whose ledger stays <= the cap 60,245,344 B at prompt + 8,192 cached tokens, fixed before the text; the LAST layers keep 3 bit, as SP of step 106 (mk106.fit / kvof). Items, seeds, order and batches = the seven specs bd15AS_{00..06}, only rid and meta differ.
n_end = 8,192 as in every arm of step 115 (mk115b's CAP is mk112b's 8,192, not 16,384), so end / force / grading are step 115's unchanged and no text can pass the length L was fitted to.
bd15AP_{k:02d}, end -> e35_d15AP, force -> d115_AP_i; check = ledger, 2-bit blocks of every layer against sim() at every token, and L = 0 texts against AS's (same rule, so the same tokens are expected; told, not failed: the cards may differ)
smoke: s115c (joint115c.py), s115cb (its twins on joint115b.py)   prefix: s115cf (rows 2 and 3, first tokens forced)"""
import json,sys,os,glob,collections
import mk115b as B
Q,R,E,CAP,T0,TE,X,M,WIN,blk,NR,rd,parts,nat,out=B.Q,B.R,B.E,B.CAP,B.T0,B.TE,B.X,B.M,B.WIN,B.blk,B.NR,B.rd,B.parts,B.nat,B.out;assert (CAP,M,WIN)==(8192,60245344,8388608)
W3,W2=851968//8,598016//8;PB=6997856;B.PL['AP']=('HX1017','HX1017_u2',PB,'SPl','hard')
use=lambda pb,n,L:pb+WIN+blk(n)*(L*W3+(8-L)*W2)
def fit(p,pb=PB,M=M): return max(L for L in range(9) if use(pb,p+CAP,L)<=M)
def sim(j,pb,p,end,M,L=0):
    """{n: ([2-bit blocks of layer 0 .. 7], bytes)} for n = p + 1 .. end cached tokens, None where nothing fits; closed formula, apart from joint115c.Row; SPs and LzO by mk115b.sim"""
    if j!='SPl': return {n:v and ([v[1]]*8,v[2]) for n,v in B.sim(j,pb,p,end,M).items()}
    return {n:([blk(n)]*(8-L)+[0]*L,use(pb,n,L)) if use(pb,n,L)<=M else None for n in range(p+1,end+1)}
def check(q,rows,pb):
    o=[]
    for r,x in enumerate(rows):
        m=x['meta'];p=len(x['prompt_ids']);la=int(q['last'][r]);L=m.get('L',0);F=sim(m['j'],pb,p,la,m['M'],L);assert la>p and None not in F.values(),(x['rid'],'does not fit');assert int(q['L'][r])==L,(x['rid'],'L')
        for n in range(p+1,la+1): assert q['ledger'][r,n]==F[n][1]<=m['M'] and q['n2l'][r,:,n].tolist()==F[n][0] and q['n2'][r,n]==F[n][0][0],(x['rid'],n,int(q['ledger'][r,n]),q['n2l'][r,:,n].tolist(),F[n])
        o.append(f'{x["rid"]}: L {L}, prompt {p}, {la-p} tokens, 2-bit blocks of the 8 layers at the end {F[la][0]} of {blk(la)}, largest ledger {max(v[1] for v in F.values())} of {m["M"]}')
    return '\n  '.join(['ledger and 2-bit blocks of every layer equal the formula at every token']+o)
def smoke():
    G=min((r for k in range(8) for r in Q.slim(E+f'HC_{k:02d}.jsonl') if 640<len(r['prompt_ids'])<900 and len(r['gen'])>4000),key=lambda r:r['group']);s=next(x for x in B.items('GS') if x['group']==G['group']);p=len(s['prompt_ids']);assert G['prompt_ids']==s['prompt_ids'];print('text',s['group'],'prompt',p,'its L by the rule',fit(p));H=G['gen'][:3300]
    g=lambda i,j,L,m,n,h=():dict(s,rid=f'{i}_{j}{L}',sched=[[1,['rsr']]],hist=list(h),t_b=max(1,len(h)),after='free',n_end=n,meta=dict({k:v for k,v in s['meta'].items() if k not in('sw','kv')},arm='s'+j,j=j,L=L,M=m,last=p+n));F=Q.FAR
    S=[g(0,'SPl',0,F,1200),g(1,'SPl',8,F,1200),g(2,'SPl',1,use(PB,p+1200,1),1200),g(3,'SPl',3,F,3400,H),g(4,'SPs',0,F,1200),g(5,'LzO',0,F,1200)];assert all(None not in sim(x['meta']['j'],PB,p,p+x['n_end'],x['meta']['M'],x['meta']['L']).values() for x in S);out('AP','s115c',S)
    T=[g(0,'SPs',0,F,1200),g(1,'LzO',0,F,1200),g(2,'SPs',0,F,1200),g(3,'LzO',0,F,3400,H),g(4,'SPs',0,F,1200),g(5,'LzO',0,F,1200)];out('AP','s115cb',T)
def prefix():
    S=rd('s115c')['rows'];r={x['rid']:x for x in Q.slim(E+'s115c.jsonl')};o=[]
    for i in(2,3):
        h=r[S[i]['rid']]['gen'];n=min(1000,len(h)-100) if i==2 else min(3350,len(h)-20);assert n>300,'the text ended too early: choose another';o.append(dict(S[i],rid=S[i]['rid']+'_f',hist=h[:n],t_b=n,after='free'))
    out('AP','s115cf',[dict(o[i%2],rid=o[i%2]['rid']+str(i)) for i in range(6)])
def scheck():
    import numpy as np;bad=0
    for n in('s115c','s115cf'):
        try: print(n,check(np.load(E+n+'.jsonl.j107.npz'),rd(n)['rows'],PB),'PASS')
        except AssertionError as e: print(n,'against the formula FAIL',e);bad=1
    return bad
def same():
    G=lambda n:{r['rid']:r for r in map(json.loads,open(E+n+'.jsonl'))};I=lambda n:[x['rid'] for x in rd(n)['rows']];a,b,f=map(G,('s115c','s115cb','s115cf'));a,b,f=([g[k] for k in I(n)] for g,n in((a,'s115c'),(b,'s115cb'),(f,'s115cf')));bad=0
    def whole(s,x,y,m=0):
        nonlocal bad
        n=sum(u!=v for u,v in zip(x['st'],y['st']));ok=x['gen']==y['gen'] and len(x['st'])==len(y['st'])>=len(x['gen'])-1>m and n==0;bad+=not ok;print(f'{s}: tokens equal {x["gen"]==y["gen"]} ({len(x["gen"])}), steps with other log-probabilities (4 decimals) {n} of {len(x["st"])}','PASS' if ok else 'FAIL')
    def other(s,x,y):
        nonlocal bad
        k=min(len(x['st']),len(y['st']));d=[t for t in range(k) if x['st'][t]!=y['st'][t]];ok=bool(d);bad+=not ok;print(f'{s}: differs in {len(d)} of {k} steps, first at step {d[0] if d else -1}; first other token {next((t for t,(u,v) in enumerate(zip(x["gen"],y["gen"])) if u!=v),-1)}','PASS' if ok else 'FAIL')
    whole('(1) SPl L = 0 = rule SPs of joint115b.py',a[0],b[0],800);whole('(1) the same inside joint115c.py',a[0],a[4],800);whole('(2) SPl L = 8 = 3 bit everywhere, joint115b.py (LzO, unreachable cap)',a[1],b[1],800);whole('(2) the same inside joint115c.py',a[1],a[5],800)
    other('(3) SPl L = 1 against L = 0',a[2],a[0]);other('(3) SPl L = 1 against L = 8',a[2],a[1]);other('    SPl L = 3, 3,300 tokens forced, against 3 bit everywhere',a[3],b[3])
    for y in f[:2]: whole(y['rid']+f', prefix of {y["t_b"]} forced = free run',y,next(x for x in a if y['rid'].startswith(x['rid']+'_f')))
    return bad
def ref(n):
    """texts with L = 0 against arm AS, which ran the same rule in the same batch"""
    k=n[-2:];S={x['group']:x for x in rd(n)['rows']};g,h=({r['group']:r['gen'] for r in Q.slim(E+f'd15{a}_{k}.jsonl')} for a in('AP','AS'));z=[c for c in S if S[c]['meta']['L']==0];return len(z),sum(g[c]==h[c] for c in z)
if __name__=='__main__':
    cmd,arms=sys.argv[1],sys.argv[2:];one=dict(smoke=smoke,prefix=prefix,scheck=scheck,same=same)
    if cmd in one: sys.exit(1 if one[cmd]() else 0)
    assert cmd in('go','end','force','check') and arms==['AP'],__doc__
    a='AP';pb,j=PB,'SPl'
    if cmd=='go':
        P=[rd(n) for n in parts('AS')];n=[x for d in P for x in d['rows']];assert len(P)==7 and len(n)==410==len({x['group'] for x in n}) and all((d['plan'],d['cmp'],d['pb'])==(*B.PL[a][:2],pb) for d in P) and all(x['n_end']==CAP and x['sched']==[[1,['rsr']]] and not x['hist'] and x['meta']['M']==M for x in n)
        l=[];u=[]
        for k,d in enumerate(P):
            o=[]
            for x in d['rows']:
                p=len(x['prompt_ids']);L=fit(p);F=sim(j,pb,p,p+CAP,M,L);assert None not in F.values() and (L==8 or None in sim(j,pb,p,p+CAP,M,L+1).values()),x['group'];l.append((x['meta']['task'],p,L));u.append(max(v[1] for v in F.values()));o.append(dict(x,rid=x['group']+'_'+a,meta=dict(x['meta'],arm='d15'+a,j=j,L=L)))
            out(a,f'bd15{a}_{k:02d}',o)
        c=lambda q:dict(sorted(collections.Counter(L for t,p,L in l if q(t)).items()));print(a,len(l),'items fit; largest ledger',max(u),'of',M,f'; unused at the last token: median {M-sorted(u)[len(u)//2]}, most {M-min(u)} B');print('texts by L: all',c(lambda t:1),'maths',c(lambda t:t=='math'),'puzzles',c(lambda t:t=='zebra'),'; prompt lengths by L',{L:(min(p for _,p,y in l if y==L),max(p for _,p,y in l if y==L)) for L in sorted({y for *_,y in l})})
    elif cmd=='check':
        import numpy as np
        for n in parts(a)+sorted(os.path.basename(f)[:-5] for f in glob.glob(R+f'e35_d15{a}.json')+glob.glob(R+f'd115_{a}_[0-9]*.json')):
            f=E+(n[1:] if n[0]=='b' else n)+'.jsonl.j107.npz'
            if n[0]!='b' and not os.path.exists(f): print(n,'not run yet');continue
            check({k:v for k,v in np.load(f).items()},rd(n)['rows'],pb);print(n,'ledger and 2-bit blocks of every layer equal the formula at every token PASS',*(('; texts with L = 0: %d, tokens equal to AS %d'%ref(n),) if n[0]=='b' else ()))
    elif cmd=='end':
        o=[]
        for x,r in nat(a):
            h=list(r['gen']);assert r['stopped'] or len(h)==CAP
            if not r['stopped'] or TE in h: continue
            assert h[-1] in(248046,248044);h[-1]=TE;x.update(rid=x['group']+'_'+a+'e',hist=h,t_b=len(h),after='free');o.append(x)
        assert len(o)<=NR;print(a,len(o),'ended inside the thinking');o and out(a,f'e35_d15{a}',o)
    else:
        from transformers import AutoTokenizer
        T=AutoTokenizer.from_pretrained(Q.A+'models/q35_4b_w4awqclipstd_bf16');o=[];tail=lambda m:[TE]+T.encode('\n\n{\n    "reasoning": "As worked out above.",\n    "solution": {\n        "House 1": {\n            "'+m['gold']['header'][1]+'": "',add_special_tokens=False)
        for x,r in nat(a):
            g=r['gen'];assert r['seed']==x['seed']
            if len(g)<=T0 or TE in g[:T0]: continue
            z=x['meta']['task']=='zebra';h=g[:T0]+(tail(x['meta']) if z else X);x.update(rid=x['group']+'@d15'+a,hist=h,t_b=len(h),n_end=T0+800 if z else len(h)+64,after='free');x['meta'].update(t0=T0,arm85='d15'+a);o.append(x)
        N=-(-len(o)//NR);print(a,'forced',len(o));[out(a,f'd115_{a}_{i}',o[i::N]) for i in range(N)]
