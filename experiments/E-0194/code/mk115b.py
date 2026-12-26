"""mk115b.py = mk115.py + arms AS AL (HX1017 + own constants, 7 MB) and BS BL (G8, 8.54 MB): S = every block 2 bit from the first token, L = 3 bit, oldest to 2 bit when full; hard panel. mk115.py go|end|force|check ARM... | smoke | prefix | scheck | same: specs for joint115.py = joint114's KB rule and state with the signed 2-bit KV code (598,016 B a block of 128 tokens in place of 589,824), cap 60,245,344 B, seeds of bHC / the hard panel of mk113.
  GS, GL = state I7:                 GS every block 2 bit from the first token (SPs), GL 3 bit, oldest block to 2 bit when full (LzO; twin of KI)     all 634 development items
  CS, CL = state HX1017 + P103:      the same two arms (CL is the twin of KC)
  HS, HL = as GS, GL on the hard panel (HL is the twin of PI, same items)
bd15ARM_{k:02d} (64 rows: the second arena takes 0.31 GiB a row), end -> e35_d15ARM, force -> d115_ARM_i"""
import json,sys,os,glob
import mk112b as Q,mk113 as Z
R,E,CAP,T0,TE,X,M,WIN,B3,blk=Q.R,Q.E,Q.CAP,Q.T0,Q.TE,Q.X,Q.M,Q.WIN,Q.B3,Q.blk;B2=598016;NR=64
I,H=('I7','P110_I7',6997856),('HX1017','P103_HX1017',6997856);PL=dict(AS=('HX1017','HX1017_u2',6997856,'SPs','hard'),AL=('HX1017','HX1017_u2',6997856,'LzO','hard'),BS=('G8','P110_G8',8544352,'SPs','hard'),BL=('G8','P110_G8',8544352,'LzO','hard'),GS=(*I,'SPs','dev'),GL=(*I,'LzO','dev'),CS=(*H,'SPs','dev'),CL=(*H,'LzO','dev'),HS=(*I,'SPs','hard'),HL=(*I,'LzO','hard'))      # plan, constants, state bytes, rule, items
rd=lambda n:json.load(open(R+n+'.json'))
def sim(j,pb,p,end,M):
    """{n: (0, 2-bit blocks, bytes)} for n = p + 1 .. end cached tokens, None where nothing fits; closed formula, apart from joint115.Row"""
    o={};k=0
    for n in range(p+1,end+1):
        t=blk(n)
        if j=='SPs': k=t
        elif t>blk(p): k=max(k,-((M-pb-WIN-B3*t)//(B3-B2)),0)
        b=pb+WIN+B3*t-(B3-B2)*k;o[n]=(0,k,b) if k<=t and b<=M else None
    return o
def check(q,rows,pb):
    o=[]
    for r,x in enumerate(rows):
        m=x['meta'];p=len(x['prompt_ids']);la=int(q['last'][r]);F=sim(m['j'],pb,p,la,m['M']);assert la>p and None not in F.values(),(x['rid'],'does not fit')
        for n in range(p+1,la+1): assert q['ledger'][r,n]==F[n][2]<=m['M'] and q['n2'][r,n]==F[n][1],(x['rid'],n,int(q['ledger'][r,n]),int(q['n2'][r,n]),F[n])
        o.append(f'{x["rid"]}: prompt {p}, {la-p} tokens, first 2-bit block at {next((n for n in F if F[n][1]),-1)}, {F[la][1]} of {blk(la)} blocks at 2 bit at the end, largest ledger {max(v[2] for v in F.values())} of {m["M"]}')
    return '\n  '.join(['ledger and 2-bit blocks equal the formula at every token']+o)
def out(a,n,rows): json.dump(dict(plan=PL[a][0],cmp=PL[a][1],mode='gen',pb=PL[a][2],kv2='signed',cvt='slope',rows=rows),open(R+n+'.json','w'));print(n,len(rows),'rows')
def items(a):
    if PL[a][4]=='hard':
        r=Z.items('PI');q=[x for x in r if all(None not in sim(j,8544352,len(x['prompt_ids']),len(x['prompt_ids'])+CAP,M).values() for j in('SPs','LzO'))];print('hard panel',len(r),'fit all four arms',len(q));return q
    r=[x for k in range(8) for x in rd(f'bHC_{k:02d}')['rows']];assert len(r)==634;return r
def parts(a): return sorted(os.path.basename(f)[:-5] for f in glob.glob(R+f'bd15{a}_[0-9][0-9].json'))
def nat(a):
    for n in parts(a):
        f=E+n[1:]+'.jsonl';open(f+'.info.json');S={x['group']:x for x in rd(n)['rows']};G={r['group']:r for r in Q.slim(f)};assert set(G)==set(S),n
        for g in S: yield S[g],G[g]
def smoke():
    G=min((r for k in range(8) for r in Q.slim(E+f'HC_{k:02d}.jsonl') if 640<len(r['prompt_ids'])<900 and len(r['gen'])>4000),key=lambda r:r['group']);s=next(x for x in items('GS') if x['group']==G['group']);p=len(s['prompt_ids']);assert len(G['gen'])>4000 and G['prompt_ids']==s['prompt_ids'];print('text',s['group'],'prompt',p);pb=I[2];cap=lambda n:pb+WIN+blk(p+n)*B2+100000;L=G['gen'][:3300]
    g=lambda i,j,m,n,h=():dict(s,rid=f'{i}_{j}',sched=[[1,['rsr']]],hist=list(h),t_b=max(1,len(h)),after='free',n_end=n,meta=dict({k:v for k,v in s['meta'].items() if k not in('sw','kv')},arm='s'+j,j=j,M=m,last=p+n))
    S=[g(0,'LzO',Q.FAR,1200),g(1,'SPs',Q.FAR,1200),g(2,'LzO',cap(1200),1200),g(3,'LzO',cap(3400),3400,L),g(4,'SPs',Q.FAR,3400,L),g(5,'LzO',cap(1200),1200)];assert all(None not in sim(x['meta']['j'],pb,p,p+x['n_end'],x['meta']['M']).values() for x in S);out('GS','s115',S);out('GS','s115h',[dict(x,meta=dict(x['meta'],j='St' if x['meta']['j']=='SPs' else 'LzO')) for x in S])
def prefix():
    S=rd('s115')['rows'];r=list(Q.slim(E+'s115.jsonl'));o=[]
    for i in(1,2):
        h=r[i]['gen'];n=min(1000,len(h)-100);assert n>300,'the text ended too early: choose another';o.append(dict(S[i],rid=S[i]['rid']+'_f',hist=h[:n],t_b=n,after='free'))
    out('GS','s115f',[dict(o[i%2],rid=o[i%2]['rid']+str(i)) for i in range(6)])
def scheck():
    import numpy as np;bad=0
    for n in('s115','s115f'):
        try: print(n,check(np.load(E+n+'.jsonl.j107.npz'),rd(n)['rows'],I[2]),'PASS')
        except AssertionError as e: print(n,'against the formula FAIL',e);bad=1
    return bad
def same():
    import numpy as np;G=lambda n:[json.loads(l) for l in open(E+n+'.jsonl')];a,h,f=map(G,('s115','s115h','s115f'));q=np.load(E+'s115.jsonl.j107.npz');bad=0
    def whole(s,x,y,m=0):
        nonlocal bad
        n=sum(u!=v for u,v in zip(x['st'],y['st']));ok=x['gen']==y['gen'] and len(x['st'])==len(y['st'])>=len(x['gen'])-1>m and n==0;bad+=not ok;print(f'{s}: tokens equal {x["gen"]==y["gen"]} ({len(x["gen"])}), steps with other log-probabilities (4 decimals) {n} of {len(x["st"])}','PASS' if ok else 'FAIL')
    whole('LzO, unreachable cap = joint114, KV 3 bit',a[0],h[0],800);whole('row 5 = row 2 (same text, same key)',a[5],a[2])
    for i in(2,3):
        p=len(a[i]['prompt_ids']);k=int(q['first'][i])-p;x,y=a[i]['st'],h[i]['st'];d=next((t for t in range(min(len(x),len(y))) if x[t]!=y[t]),-1);ok=k>0 and d>=k;bad+=not ok;print(f'{a[i]["rid"]}: = joint114 in every step before the first 2-bit block (after {k} steps); first other step {d}','PASS' if ok else 'FAIL')      # step t reads p + t cached tokens
    for y in f[:2]: whole(y['rid']+f', prefix of {y["t_b"]} forced = free run',y,next(x for x in a if y['rid'].startswith(x['rid']+'_f')))
    l=lambda x,i:sum(v[0] for v in x[i]['st'][:3298])/3298;print(f'mean log-probability of the forced 3,298 tokens: signed LzO {l(a,3):.4f}, SPs {l(a,4):.4f}; joint114 KIVI LzO {l(h,3):.4f}, St {l(h,4):.4f} (one text: no result)');return bad
if __name__=='__main__':
    cmd,arms=sys.argv[1],sys.argv[2:];one=dict(smoke=smoke,prefix=prefix,scheck=scheck,same=same)
    if cmd in one: sys.exit(1 if one[cmd]() else 0)
    assert cmd in('go','end','force','check') and arms and set(arms)<=set(PL),__doc__
    for a in arms:
        _,_,pb,j,_=PL[a]
        if cmd=='go':
            r=items(a);N=-(-len(r)//NR);F=[sim(j,pb,len(x['prompt_ids']),len(x['prompt_ids'])+CAP,M) for x in r];bad=[x['group'] for x,f in zip(r,F) if None in f.values()];assert not bad,('do not fit',len(bad));print(a,len(r),'items fit; largest ledger',max(v[2] for f in F for v in f.values()),'of',M)
            for k in range(N): out(a,f'bd15{a}_{k:02d}',[dict(x,rid=x['group']+'_'+a,sched=[[1,['rsr']]],t_b=1,after='free',n_end=CAP,meta=dict(x['meta'],arm='d15'+a,j=j,M=M,last=len(x['prompt_ids'])+CAP)) for x in r[k::N]])
        elif cmd=='check':
            import numpy as np
            for n in parts(a): check({k:v for k,v in np.load(E+n[1:]+'.jsonl.j107.npz').items()},rd(n)['rows'],pb);print(n,'ledger and 2-bit blocks equal the formula at every token PASS')
        elif cmd=='end':
            o=[]
            for x,r in nat(a):
                h=list(r['gen']);assert r['stopped'] or len(h)==CAP
                if not r['stopped'] or TE in h: continue
                assert h[-1] in(248046,248044);h[-1]=TE;x.update(rid=x['group']+'_'+a+'e',hist=h,t_b=len(h),after='free');o.append(x)
            N=-(-len(o)//NR);print(a,len(o),'ended inside the thinking');[out(a,f'e35_d15{a}'+(f'_{i}' if N>1 else ''),o[i::N]) for i in range(N)]
        else:
            from transformers import AutoTokenizer
            T=AutoTokenizer.from_pretrained(Q.A+'models/q35_4b_w4awqclipstd_bf16');o=[];tail=lambda m:[TE]+T.encode('\n\n{\n    "reasoning": "As worked out above.",\n    "solution": {\n        "House 1": {\n            "'+m['gold']['header'][1]+'": "',add_special_tokens=False)
            for x,r in nat(a):
                g=r['gen'];assert r['seed']==x['seed']
                if len(g)<=T0 or TE in g[:T0]: continue
                z=x['meta']['task']=='zebra';h=g[:T0]+(tail(x['meta']) if z else X);x.update(rid=x['group']+'@d15'+a,hist=h,t_b=len(h),n_end=T0+800 if z else len(h)+64,after='free');x['meta'].update(t0=T0,arm85='d15'+a);o.append(x)
            N=-(-len(o)//NR);print(a,'forced',len(o));[out(a,f'd115_{a}_{i}',o[i::N]) for i in range(N)]
