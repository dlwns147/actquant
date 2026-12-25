"""mk106.py: step 106 specs (host or container). Arms: 634 development items, seeds and prompts of bHC_{00..07} (= step 80 / 100, seed 1), cap 8,192.
go ARM...: bd6ARM_{00..07}.json and s106.json (smoke, 4 rows), s106h / s106t (the same rows for the plain drivers, KV 3 / 2 bit); the switch times are checked against the ledger for every prompt first
end ARM...: end rule (mk91e.py): texts that ended inside the thinking, tokens replayed, end token replaced by </think>, then free to 8,192 -> e35_d6ARM.json (none written if there are none)
force ARM...: enforced end (mk98d.py): texts still thinking at 7,392 generated tokens -> </think> + opened answer (maths 64 tokens, puzzles 800) -> d106_ARM_{i}.json
end and force replay the whole prefix from the prompt under the arm's own meta (sw, kv), so through the same switches at the same counts"""
import json,os,sys
A=next(p for p in('/data-store1/leesangjun/SSD/SJ/actquant_rloop/','/SSD/actquant_rloop/') if os.path.exists(p+'E-0194/b/results'));R=A+'E-0191/specs/';E=A+'E-0194/b/';NEVER=1<<30;CAP=8192;T0=7392;TE=248069;X=[248069,271,332,18770,21134,332,271,13682,198,59,76367,90]
KO=[6656,6912,7296,7552,7936,8320,8704,9216];KF=[3968,4096,4224,4480,4736,4864,5120,5376];H,DB,A2=('HX1017','HX1017_u2'),('DB7','DB7_u2'),('A2','A2');PB,WIN,XB=6997856,8388608,25165824;M=PB+WIN+4608*(1543+CAP)
ARM=dict(ST=(H,0,2),SP=(H,0,'fit'),KO=(H,0,KO),JS=(H,3968,KO),JP=(DB,3968,KO),PO=(DB,0,KO),JA=(A2,3968,KO),KF=(H,5760,KF))      # plan, state switch (0 = from the prompt on), KV: width or the 8 layer times
rd=lambda n:json.load(open(R+n+'.json'));sc=lambda s:[[1,['rsr']]] if s==0 else [[1,['exact']],[NEVER,['rsr']]]      # NEVER does not fire: it makes br190.main install the codec step
def out(n,p,rows): json.dump(dict(plan=p[0],cmp=p[1],rows=rows),open(R+n+'.json','w'));print(n,p[0],p[1],len(rows),'rows')
def slim(f):
    for l in open(f): i,e=l.index('"st": ['),l.rindex('"stopped"');yield json.loads(l[:i]+l[e:])
fit=lambda p:max(j for j in range(9) if PB+WIN+(p+CAP-128)//128*(589824*(8-j)+851968*j)//8<=M)      # 3-bit layers that fit at the last token of this prompt (known before generation); the LAST layers keep them, = what KO holds there
kvof=lambda a,p:[2]*(8-fit(p))+[3]*fit(p) if ARM[a][2]=='fit' else ARM[a][2]
def peak(a,p,end):
    _,s,_=ARM[a];k=kvof(a,p);mx_=isinstance(k,list) and set(k)<={2,3};m=0
    for n in range(p,p+end): nb=(n-128)//128 if n>128 else 0;w=sum((589824 if (k==2 or k!=3 and n>=u) else 851968)//8 for u in(k if isinstance(k,list) else [0]*8)) if not mx_ else (n-128)//128*sum({2:589824,3:851968}[u]//8 for u in k)//max(nb,1) if n>128 else 0;m=max(m,(XB if s and n<s else PB)+WIN+nb*w)
    return m
cmd,arms=sys.argv[1],sys.argv[2:];assert arms and set(arms)<=set(ARM),__doc__
if cmd=='go':
    B=[rd(f'bHC_{k:02d}')['rows'] for k in range(8)];assert sum(map(len,B))==634 and all(x['sched']==[[1,['rsr']]] and not x['hist'] and not x['actions'] for b in B for x in b);P=[len(x['prompt_ids']) for b in B for x in b];assert max(P)==1543
    f=lambda x,a,**k:dict(x,rid=x['group']+'_'+a,sched=sc(ARM[a][1]),n_end=CAP,meta=dict(x['meta'],arm='d6'+a,sw=ARM[a][1],kv=kvof(a,len(x['prompt_ids'])),M=M,**k))
    for a in arms:
        m=max(peak(a,p,CAP) for p in set(P));print(a,f'largest ledger over all {len(P)} prompts {m} of M {M}, room {M-m}');assert m<=M
        for k in range(8): out(f'bd6{a}_{k:02d}',ARM[a][0],[f(x,a) for x in B[k]])
    if arms==['SP']:
        import collections;print('3-bit layers that fit:',sorted(collections.Counter(fit(p) for p in P).items()))
        for p in P: e=p+CAP;assert sum(u>e-1 for u in KO)<=fit(p),(p,fit(p))
        S=[x for x in sorted((x for b in B for x in b),key=lambda x:len(x['prompt_ids'])) if len(x['prompt_ids'])>260][:1]*3;W=([2]*4+[3]*4,[3]*8,[2]*8);out('s106p',H,[dict(x,rid=f'p{i}',sched=sc(0),n_end=700,t_b=1,meta=dict(x['meta'],arm='s',sw=0,kv=w,M=M)) for i,(x,w) in enumerate(zip(S,W))]+[dict(x,rid=f'q{w}',sched=sc(0),n_end=700,t_b=1,meta=dict(x['meta'],arm='s',sw=0,kv=w,M=M)) for x,w in zip(S,(3,2))]);sys.exit()
    G={r['group']:len(r['gen']) for k in range(8) for r in slim(E+f'HC_{k:02d}.jsonl')};S=sorted((x for b in B for x in b if len(x['prompt_ids'])<290 and G[x['group']]>4000),key=lambda x:x['group'])[:1];assert S;S=S*4;print('smoke text',S[0]['group'],'prompt',len(S[0]['prompt_ids']));kv=[512,512,640,640,640,768,768,768];V=[(300,kv),(0,kv),(0,3),(0,2)];g=lambda s,i,a,sw,k:dict(s,rid=f'{s["group"]}_{i}{a}',sched=sc(sw),n_end=1200,t_b=1,meta=dict(s['meta'],arm='s'+a,sw=sw,kv=k,M=M))
    out('s106',H,[g(s,i,a,*v) for i,(s,a,v) in enumerate(zip(S,('JS','KO','HC','ST'),V))])
    for n in 'ht': json.dump(dict(plan='HX1017',rows=[dict(g(s,i,n,0,3),sched=[[1,['rsr']]]) for i,s in enumerate(S)]),open(R+f's106{n}.json','w'))
elif cmd=='end':
    for a in arms:
        o=[];n=0
        for k in range(8):
            J=rd(f'bd6{a}_{k:02d}');open(E+f'd6{a}_{k:02d}.jsonl.info.json');G={r['group']:r for r in slim(E+f'd6{a}_{k:02d}.jsonl')};assert len(G)==len(J['rows'])
            for x in J['rows']:
                g=G[x['group']];n+=1;h=list(g['gen']);assert g['stopped'] or len(h)==CAP==x['n_end']
                if not g['stopped'] or TE in h: continue
                assert h[-1] in(248046,248044),h[-3:];h[-1]=TE;x.update(rid=x['group']+'_'+a+'e',hist=h,t_b=len(h),after='free');o.append(x)
        assert n==634;print(a,len(o),'of',n,'ended inside the thinking')
        if o: out(f'e35_d6{a}',ARM[a][0],o)
elif cmd=='force':
    try: from transformers import AutoTokenizer;T=AutoTokenizer.from_pretrained(A+'models/q35_4b_w4awqclipstd_bf16');enc=lambda s:T.encode(s,add_special_tokens=False)
    except ImportError: from tokenizers import Tokenizer;T=Tokenizer.from_file(A+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');enc=lambda s:T.encode(s,add_special_tokens=False).ids
    tail=lambda m:[TE]+enc('\n\n{\n    "reasoning": "As worked out above.",\n    "solution": {\n        "House 1": {\n            "'+m['gold']['header'][1]+'": "')
    for a in arms:
        o=[];n=0
        for k in range(8):
            open(E+f'd6{a}_{k:02d}.jsonl.info.json');S={x['group']:x for x in rd(f'bd6{a}_{k:02d}')['rows']}
            for r in slim(E+f'd6{a}_{k:02d}.jsonl'):
                n+=1;x=S[r['group']];g=r['gen'];assert r['seed']==x['seed']
                if len(g)<=T0 or TE in g[:T0]: continue
                z=x['meta']['task']=='zebra';h=g[:T0]+(tail(x['meta']) if z else X);x.update(rid=x['group']+'@d6'+a,hist=h,t_b=len(h),n_end=T0+800 if z else len(h)+64,after='free');x['meta'].update(t0=T0,arm85='d6'+a);o.append(x)
        assert n==634;N=-(-len(o)//100);print(a,'forced',len(o),'of',n);[out(f'd106_{a}_{i}',ARM[a][0],o[i::N]) for i in range(N)]
else: sys.exit(__doc__)
