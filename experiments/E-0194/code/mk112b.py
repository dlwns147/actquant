"""mk112b.py = mk112.py + arm K8: plan G8 (published cost, 8.54 MB), items as KU. mk112.py = mk109.py + arm KI (step 112): KB rule, state plan I7 (E-0194/I7.pt, constants P110_I7), 7 MB, all 634 items.
Arm X6 = upper bound of the joint arm J6: 11.45 MB state on the items that fit KU but not K6, their own cap raised just enough for all-2-bit KV at the last token (over the common cap at the end only).
mk109.py = mk107.py for step 109, arms KU (state U4S, 8,544,352 B) and K6 (all heads 6 bit, 11,452,512 B), KV narrowed block by block as in KB at the same cap; prompts that leave no room are left out (there KB counts). Original text: mk107.py (host or container): step 107 specs, mode 'gen' of joint107.py. Arms KB (= LzO, KV only) and JB (= LzK, joint, KV first), plan HX1017 + HX1017_u2, cap M = 60,245,344 B for EVERY item.
go ARM...: bd9ARM_{00..07}: the 634 development items, prompts and seeds of bHC_{00..07}, 8,192 tokens; the ledger is walked for every prompt length first: every item must fit at every token
end ARM...: end rule: texts that ended inside the thinking, tokens replayed, end token replaced by </think>, then free to 8,192 -> e35_d9ARM    force ARM...: texts still thinking at 7,392 -> </think> + opened answer (maths 64 tokens, puzzles 800) -> d109_ARM_{i}   (both = mk106.py)
smoke: s107 (6 rows of one text), s107h (plain cmp191.py, KV 3 bit), s107n (dyn106.py, FP16 state, no switch)    prefix: s107f, from s107's own output: its rows 2 and 3 with their first tokens forced    check: ledgers against sim()    same: tokens and log-probabilities, both PASS / FAIL
sim = the policy as a closed formula of the cached tokens, written apart from joint107.Row"""
import json,os,sys
A=next((p for p in('/data-store1/leesangjun/SSD/SJ/actquant_rloop/','/SSD/actquant_rloop/') if os.path.exists(p+'E-0194/b')),'');R=A+'E-0191/specs/';E=A+'E-0194/b/';NEVER=1<<30;CAP=8192;T0=7392;TE=248069;X=[248069,271,332,18770,21134,332,271,13682,198,59,76367,90]
PBS=dict(K8=8544352,KI=6997856,KU=8544352,K6=11452512,X6=11452512);PLN=dict(K8='G8',KI='I7',KU='U4S',K6='U6',X6='U6');NIT=dict(K8=627,KI=634,KU=627,K6=429,X6=198);WIN,XB,B3,B2=8388608,25165824,851968,589824;M=60245344;ARM=dict(K8='LzO',KI='LzO',KU='LzO',K6='LzO',X6='LzO');cap=lambda a,p:PBS['X6']+WIN+B2*blk(p+CAP) if a=='X6' else M;fits=lambda a,p:None not in sim(a,p,p+CAP,cap(a,p)).values() and (a!='X6' or None in sim('K6',p,p+CAP,M).values() and None not in sim('KU',p,p+CAP,M).values());FAR=1<<40
sc=lambda a:[[1,['rsr']]] if a in PBS else [[1,['exact']],[NEVER,['rsr']]]      # NEVER does not fire: it makes br190.main install the codec step
blk=lambda n:max(0,(n-128)//128)
def sim(a,p,end,M):
    """{n: (state still FP16, number of 2-bit blocks, bytes)} for n = p + 1 .. end cached tokens; None where nothing fits"""
    PB=PBS[a];o={};x=False;k=0;c=lambda y:max(0,-((M-y)//(B3-B2)))      # smallest number of 2-bit blocks that brings y bytes under M
    for n in range(p+1,end+1):
        t=blk(n)
        if t!=blk(n-1) or n==p+1:
            if t==blk(p): need=0
            else:
                need=c((XB if x else PB)+WIN+B3*t)
                if x and need>t: x=False;k=t;need=c(PB+WIN+B3*t)
            k=max(k,need)
        b=(XB if x else PB)+WIN+B3*t-(B3-B2)*k;o[n]=(x,k,b) if k<=t and b<=M else None
    return o
def check(q,rows):
    """OUT.j107.npz against sim at every token -> text; raises on a difference"""
    o=[];led,n2=q['ledger'],q['n2']
    for r,x in enumerate(rows):
        m=x['meta'];a=m['arm'][-2:];p=len(x['prompt_ids']);la=int(q['last'][r]);F=sim(a,p,la,m['M']);assert la>p and None not in F.values(),(x['rid'],'does not fit')
        for n in range(p+1,la+1): assert led[r,n]==F[n][2]<=m['M'] and n2[r,n]==F[n][1],(x['rid'],n,int(led[r,n]),int(n2[r,n]),F[n])
        cv=next((n for n in F if a=='JB' and not F[n][0]),-1);assert int(q['state'][r])==(p if a in PBS else cv),(x['rid'],int(q['state'][r]),cv);fr=next((n for n in F if F[n][1]),-1);assert int(q['first'][r])==fr
        g=[blk(n)-F[n][1] for n in F if cv>0 and n>=cv];ag=next((n for n in F if cv>0 and n>cv and F[n][1]>F[cv][1]),-1);o.append(f'{x["rid"]}: {la-p} tokens, first block to 2 bit at {fr}, state converted at {cv}'+(f', 3-bit blocks {g[0]} -> {max(g)} after it, narrowing again from {ag}' if g else '')+f', largest ledger {max(v[2] for v in F.values())} of {m["M"]}')
    return '\n  '.join(['ledger, 2-bit blocks and switch counts equal the formula at every token']+o)
rd=lambda n:json.load(open(R+n+'.json'))
def out(n,rows,**k): a=next(x for x in PLN if x in n);k['a']=a;k['cmp']=('P110_' if a in('KI','K8') else 'P103_')+PLN[a];json.dump(dict(plan=PLN[k.pop('a')],**({'mode':'gen'}|k),rows=rows),open(R+n+'.json','w'));print(n,len(rows),'rows')
def slim(f):
    for l in open(f): i,e=l.index('"st": ['),l.rindex('"stopped"');yield json.loads(l[:i]+l[e:])
def natural(a,k): f=E+f'd9{a}_{k:02d}.jsonl';open(f+'.info.json');return slim(f)
def main():
    cmd,arms=(sys.argv+[''])[1],sys.argv[2:];assert cmd in('smoke','prefix','check','same') or cmd in('go','end','force') and arms and set(arms)<=set(ARM),__doc__
    if cmd=='go':
        B=[rd(f'bHC_{k:02d}')['rows'] for k in range(8)];P=[len(x['prompt_ids']) for b in B for x in b];assert len(P)==634 and max(P)==1543 and all(x['sched']==[[1,['rsr']]] and not x['hist'] and not x['actions'] for b in B for x in b)
        for a in arms:
            B=[[x for x in b if fits(a,len(x['prompt_ids']))] for b in [rd(f'bHC_{k:02d}')['rows'] for k in range(8)]];P=[len(x['prompt_ids']) for b in B for x in b]
            assert len(P)==NIT[a];S={p:sim(a,p,p+CAP,cap(a,p)) for p in set(P)};bad=[p for p in S if None in S[p].values()];assert not bad,('does not fit',bad);f=lambda g:(lambda v:f'{min(v)} to {max(v)}' if v else 'never')([n for n in map(g,S.values()) if n]);print(a,f'all {len(P)} items fit at every token: largest ledger {max(v[2] for s in S.values() for v in s.values())} of {M}; first block to 2 bit at',f(lambda s:next((n for n in s if s[n][1]),0)),'; state converted at',f(lambda s:next((n for n in s if a=="JB" and not s[n][0]),0)),'; 3-bit blocks at the last token',f(lambda s:blk(max(s))-s[max(s)][1]))
            if a=='X6': B=[sum(B[:4],[])[:99],sum(B,[])[99:]]
            for k in range(2 if a=="X6" else 8): out(f'bd9{a}_{k:02d}',[dict(x,rid=x['group']+'_'+a,sched=sc(a),n_end=CAP,meta=dict(x['meta'],arm='d9'+a,j=ARM[a],M=cap(a,len(x['prompt_ids'])),last=len(x['prompt_ids'])+CAP)) for x in B[k]])
    elif cmd=='smoke':
        s=rd('s106')['rows'][0];G=next(r for k in range(8) for r in slim(E+f'HC_{k:02d}.jsonl') if r['group']==s['group']);p=len(s['prompt_ids']);assert len(G['gen'])>4000 and G['prompt_ids']==s['prompt_ids'];print('text',s['group'],'prompt',p)
        g=lambda i,a,m,n,h=():dict(s,rid=f'{i}_{a}',sched=sc(a),hist=list(h),t_b=max(1,len(h)),after='free',n_end=n,meta=dict({k:v for k,v in s['meta'].items() if k not in('sw','kv')},arm='s'+a,j=ARM[a],M=m,last=p+n));base=PB+WIN;L=G['gen'][:3300]
        S=[g(0,'KB',FAR,1200),g(1,'JB',FAR,1200),g(2,'KB',base+blk(p+1200)*B2+100000,1200),g(3,'JB',XB+WIN+4*B2+100000,1200),g(4,'KB',base+blk(p+3400)*B2+100000,3400,L),g(5,'JB',XB+WIN+4*B2+100000,3400,L)];assert all(None not in sim(a,p,p+x['n_end'],x['meta']['M']).values() for a,x in zip(('KB','JB')*3,S));out('s107',S)
        out('s107h',[dict(S[0],rid=f'h{i}') for i in range(6)]);out('s107n',[dict(S[1],rid=f'n{i}',meta=dict(S[1]['meta'],sw=1<<20,kv=3)) for i in range(6)])
    elif cmd=='prefix':
        S=rd('s107')['rows'];r=list(slim(E+'s107.jsonl'));o=[]
        for i in(2,3):
            h=r[i]['gen'];n=min(1000,len(h)-100);sw=[k for k,v in sim(('KB','JB')[i-2],len(S[i]['prompt_ids']),len(S[i]['prompt_ids'])+n,S[i]['meta']['M']).items() if v[1] and (i==2 or not v[0])];assert sw,'the text ended before its switches: choose another text';o.append(dict(S[i],rid=S[i]['rid']+'_f',hist=h[:n],t_b=n,after='free'))
        out('s107f',[dict(o[i%2],rid=o[i%2]['rid']+str(i)) for i in range(6)])
    elif cmd=='check':
        import numpy as np;bad=0
        for n in('s107','s107f'):
            try: print(n,check(np.load(E+n+'.jsonl.j107.npz'),rd(n)['rows']),'PASS')
            except AssertionError as e: print(n,'against the formula FAIL',e);bad=1
        sys.exit(bad)
    elif cmd=='same':
        import numpy as np;G=lambda n:[json.loads(l) for l in open(E+n+'.jsonl')];a,h,o,f=map(G,('s107','s107h','s107n','s107f'));q=np.load(E+'s107.jsonl.j107.npz');bad=0
        def cmp(s,x,y,m=0):
            nonlocal bad
            n=sum(u!=v for u,v in zip(x['st'],y['st']));ok=x['gen']==y['gen'] and len(x['st'])==len(y['st'])>=len(x['gen'])-1>m and n==0;bad+=not ok;print(f'{s}: tokens equal {x["gen"]==y["gen"]} ({len(x["gen"])}), steps with other log-probabilities (4 decimals) {n} of {len(x["st"])}','PASS' if ok else 'FAIL')
        cmp('KB, unreachable cap = plain deployed driver, KV 3 bit',a[0],h[0],800);cmp('JB, unreachable cap = dyn106.py, FP16 state, no switch',a[1],o[1],800)
        for i in(2,3):
            p=len(a[i]['prompt_ids']);k=int(q['first'][i])-p;x,y=a[i]['st'],a[i-2]['st'];d=next((t for t in range(min(len(x),len(y))) if x[t]!=y[t]),-1);ok=k>0 and d>=k;bad+=not ok;print(f'{a[i]["rid"]}: like the same arm with an unreachable cap until its first switch (after {k} steps); first other log-probability at step {d}','PASS' if ok else 'FAIL')      # step t reads p + t cached tokens; the switch comes after step k - 1
        for y in f[:2]: cmp(y['rid']+', prefix of %d forced = free run'%y['t_b'],y,next(x for x in a if y['rid'].startswith(x['rid']+'_f')))
        sys.exit(bad>0)
    elif cmd=='end':
        for a in arms:
            o=[];n=0
            for k in range(2 if a=="X6" else 8):
                J=rd(f'bd9{a}_{k:02d}')['rows'];G={r['group']:r for r in natural(a,k)};assert len(G)==len(J)
                for x in J:
                    g=G[x['group']];n+=1;h=list(g['gen']);assert g['stopped'] or len(h)==CAP==x['n_end']
                    if not g['stopped'] or TE in h: continue
                    assert h[-1] in(248046,248044),h[-3:];h[-1]=TE;x.update(rid=x['group']+'_'+a+'e',hist=h,t_b=len(h),after='free');o.append(x)
            assert n==NIT[a];print(a,len(o),'of',n,'ended inside the thinking')
            if o: out(f'e35_d9{a}',o)
    else:
        try: from transformers import AutoTokenizer;T=AutoTokenizer.from_pretrained(A+'models/q35_4b_w4awqclipstd_bf16');enc=lambda s:T.encode(s,add_special_tokens=False)
        except ImportError: from tokenizers import Tokenizer;T=Tokenizer.from_file(A+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');enc=lambda s:T.encode(s,add_special_tokens=False).ids
        tail=lambda m:[TE]+enc('\n\n{\n    "reasoning": "As worked out above.",\n    "solution": {\n        "House 1": {\n            "'+m['gold']['header'][1]+'": "')
        for a in arms:
            o=[];n=0
            for k in range(2 if a=="X6" else 8):
                S={x['group']:x for x in rd(f'bd9{a}_{k:02d}')['rows']}
                for r in natural(a,k):
                    n+=1;x=S[r['group']];g=r['gen'];assert r['seed']==x['seed']
                    if len(g)<=T0 or TE in g[:T0]: continue
                    z=x['meta']['task']=='zebra';h=g[:T0]+(tail(x['meta']) if z else X);x.update(rid=x['group']+'@d9'+a,hist=h,t_b=len(h),n_end=T0+800 if z else len(h)+64,after='free');x['meta'].update(t0=T0,arm85='d9'+a);o.append(x)
            assert n==NIT[a];N=-(-len(o)//100);print(a,'forced',len(o),'of',n);[out(f'd109_{a}_{i}',o[i::N]) for i in range(N)]
if __name__=='__main__': main()
