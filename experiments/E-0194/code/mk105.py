"""mk105.py replay | gen | force: step 105 specs (container; specs -> E-0191/specs).
replay: j105_{0,1}: the 32 texts of r104_{0,1}, rows E, St, LzS, LzK and W4096h (FP16 state to 4,096 tokens, then narrowed, KV 3 bit), read to the token prompt + 8,192 the budget is made for (step 104 stopped at 8,192 in all; the same recorded texts E-0190/out/d/EE_0 go on). j105_s: smoke, 1 text to 3,968 tokens,
  budget = exact state + window + 3-bit KV of 512 tokens, so that every phase occurs. j105_e, j105_t: the same rows, all E (kind F, br184b.py) / all St (cmp191.py + brj190.py), for the plain drivers
gen: the 634 development items and seeds of bHC_{00..07}, one spec per arm: bJE, bJT (St), bJS (LzS), bJK (LzK) _{00..07}, cap 8,192, budget at prompt + 8,192; smoke s105g (2 items x 4 arms)
force (after gen has run): texts of each arm still thinking at 7,392 -> </think> + opened answer (tails and limits of mk88.py), prefix through the arm's own policy -> d105_{E,T,S,K}_{i}. NOT TO BE RUN BEFORE THE USER'S WORD, as gen"""
import json,os,sys
A='/SSD/actquant_rloop/';R=A+'E-0191/specs/';E=A+'E-0194/b/';NEVER=1<<30;J=dict(E='E',T='St',S='LzS',K='LzK');CAP=8192;T0=7392;TE=248069;X=[248069,271,332,18770,21134,332,271,13682,198,59,76367,90]
sc=lambda j:[[1,['rsr']]] if j=='St' else [[1,['exact']],[NEVER,['rsr']]]      # the second entry never fires: it makes br190.main install the codec step
def w(n,mode,rows): json.dump(dict(plan='HX1017',mode=mode,rows=rows),open(R+n+'.json','w'));print(n,mode,len(rows),'rows')
def rd(n): return json.load(open(R+n+'.json'))['rows']
if sys.argv[1]=='replay':
    O={r['group']:r for r in map(json.loads,open(A+'E-0190/out/d/EE_0.jsonl'))}
    def rows(g,end=None,M=None,h16=4096):
        r=O[g];p=len(r['prompt_ids']);last=p+CAP;n=(end or last)-p+1;assert len(r["gen"])>=n,(g,len(r['gen']));h=r["gen"][:n]
        return [dict(rid=f'{g}_{j}',group=g,prompt_ids=r['prompt_ids'],hist=h,kind='Q',t_b=len(h),actions=[],after='forced',seed=r['seed'],n_end=len(h),klref=None,sched=sc(j),meta=dict(j=j,last=last,task=r['meta']['task'],item=r['meta']['item'],**(dict(M=M) if M else {}))) for j in [*J.values(),f'W{h16}h']]
    for i in(0,1):
        G=rd(f'r104_{i}')[::5];assert all(O[x['group']]['gen'][:len(x['hist'])]==x['hist'] and O[x['group']]['prompt_ids']==x['prompt_ids'] for x in G);w(f'j105_{i}','replay',[y for x in G for y in rows(x['group'])])
    S=rows(rd('r104_s')[0]['group'],3968,25165824+8388608+3*851968,1024);w('j105_s','replay',S);w('j105_e','replay',[dict(x,rid=x['rid']+'_e',kind='F',sched=[]) for x in S]);w('j105_t','replay',[dict(x,rid=x['rid']+'_t',sched=sc('St')) for x in S])
elif sys.argv[1]=='gen':
    f=lambda x,j,**k:dict(x,sched=sc(j),n_end=CAP,meta=dict(x['meta'],j=j,last=len(x['prompt_ids'])+CAP),**k);n=0
    for k in range(8):
        B=rd(f'bHC_{k:02d}');n+=len(B);assert all(x['sched']==[[1,['rsr']]] and not x['hist'] and not x['actions'] for x in B)
        for a,j in J.items(): w(f'bJ{a}_{k:02d}','gen',[f(x,j) for x in B])
        if k==0: w('s105g','gen',[dict(y,rid=y['rid']+j,n_end=1200) for x in B[:2] for j in J.values() for y in(f(x,j),)])
    assert n==634,n
elif sys.argv[1]=='force':
    from transformers import AutoTokenizer
    T=AutoTokenizer.from_pretrained(A+'models/q35_4b_w4awqclipstd_bf16');tail=lambda m:[TE]+T.encode('\n\n{\n    "reasoning": "As worked out above.",\n    "solution": {\n        "House 1": {\n            "'+m['gold']['header'][1]+'": "',add_special_tokens=False)
    for a in J:
        o=[];c=0
        for k in range(8):
            S={x['group']:x for x in rd(f'bJ{a}_{k:02d}')}
            for l in open(E+f'J{a}_{k:02d}.jsonl'):
                i,e=l.index('"st": ['),l.rindex('"stopped"');r=json.loads(l[:i]+l[e:]);c+=1;x=S[r['group']];g=r['gen']
                if len(g)<=T0 or TE in g[:T0]: continue
                z=x['meta']['task']=='zebra';h=g[:T0]+(tail(x['meta']) if z else X);x.update(rid=x['group']+'@J'+a,hist=h,t_b=len(h),n_end=T0+800 if z else len(h)+64);x['meta'].update(t0=T0,arm85='J'+a);o.append(x)
        assert c==634,(a,c);N=-(-len(o)//78);[w(f'd105_{a}_{i}','gen',o[i::N]) for i in range(N)]
else: sys.exit(__doc__)
