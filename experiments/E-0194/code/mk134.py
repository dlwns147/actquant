"""mk134.py = mk133.py + arms GW (W32) GD (D32) on step 132's 634 items (step 134). mk133.py = mk132c.py + arms FA (E32) FC (DB7) FH (HX1017, assembled constants) on all 746 items of the second pool that fit (step 133). mk132c.py = mk132.py with the true bytes of DB7 (6,998,368). mk132.py = mk114k.py + arms EA (E32) EB (D32e) EC (DB7, assembled constants), step 132: KC's items, seeds, batches, rule. mk114k.py = mk113.py + arm KC (step 114): KB with the constants put together from uniform widths. mk113.py go|end|force|check ARM... (container): step 113 specs on the policy of mk112b.sim (KB's rule, cap 60,245,344 B). Drivers: joint107.py for PB (HX1017 + HX1017_u2 = KB), joint113.py for the others.
E7 = state I7 (7 MB) on the KV schedule of the 8.54 MB state (= K8's), the 198 long-prompt development puzzles (items of X6), seeds of bHC.
PB, PI, P8 = KB, KI, K8 on the HARD PANEL of the second pool (746 items of step 62, seeds of step 88): puzzles of 5 or 6 houses or with a prompt of 768 tokens or more, and the 200 maths of levels 4 and 5; items that do not fit P8 left out of all three.
end / force as mk109.py -> e35_d13ARM, d113_ARM_i"""
import json,sys,os,glob
import mk112b as Q
R,E,CAP,T0,TE,X,M=Q.R,Q.E,Q.CAP,Q.T0,Q.TE,Q.X,Q.M
Q.PBS['KD']=6998368;Q.ARM['KD']=Q.ARM['KI']      # DB7 holds 512 B more than the 7 MB budget; same cap, its own bytes in the ledger
PL=dict(GW=('W32','P124_W32','KI'),GD=('D32','P124_D32','KI'),FA=('E32','P124_E32','KI'),FC=('DB7','P103_DB7','KD'),FH=('HX1017','P103_HX1017','KI'),EA=('E32','P124_E32','KI'),EB=('D32e','P124_D32e','KI'),EC=('DB7','P103_DB7','KD'),KC=('HX1017','P103_HX1017','KI'),E7=('I7','P110_I7','K8'),PB=('HX1017','HX1017_u2','KI'),PI=('I7','P110_I7','KI'),P8=('G8','P110_G8','K8'))      # plan, constants, arm of Q.sim that has its state bytes
rd=lambda n:json.load(open(R+n+'.json'))
def held(plan):      # state bytes the plan really holds; step 132 lost two launches to a wrong name and to 512 B that only the engine checked
    import torch
    f={'DB7':'E-0189/plans/DB7.pt','HX1017':'E-0183/plans/HX1017.pt'}.get(plan,f'E-0194/{plan}.pt');b=[int(x) for q in torch.load(Q.A+f,weights_only=False)['plan'].values() for x in q[0].tolist()];assert len(b)==768
    return sum(x*2048+256+(1024 if x==2 else 256) for x in b)+8*264*768+96
def out(a,n,rows): assert a=='E7' or held(PL[a][0])==Q.PBS[PL[a][2]],(a,'plan bytes',held(PL[a][0]),Q.PBS[PL[a][2]]);assert os.path.exists(Q.A+f'E-0191/out/coef/{PL[a][1]}_cmp.npz'),PL[a][1];json.dump(dict(plan=PL[a][0],cmp=PL[a][1],mode='gen',pb=Q.PBS[PL[a][2]],rows=rows),open(R+n+'.json','w'));print(n,len(rows),'rows')
def items(a):
    if a in('GW','GD','EA','EB','EC','KC'): r=[x for k in range(8) for x in rd(f'bHC_{k:02d}')['rows']];assert len(r)==634;return r
    if a=='E7':
        T={x['group'] for k in(0,1) for x in rd(f'bd9X6_0{k}')['rows']};r=[x for k in range(8) for x in rd(f'bHC_{k:02d}')['rows'] if x['group'] in T];assert len(r)==198;return r
    A={x['group']:x for f in glob.glob(R+'bfz_A2u_0?.json')+glob.glob(R+'bfz_A2u_m?.json') for x in json.load(open(f))['rows']};assert len(A)==746
    if a[0]=='F':
        r=[A[g] for g in sorted(A)];assert all(not x['hist'] and not x['actions'] for x in r);r=[x for x in r if None not in Q.sim('KD',len(x['prompt_ids']),len(x['prompt_ids'])+CAP,M).values()];print('second pool, fit',len(r));return r
    h=lambda x:len(x['meta']['gold']['rows']);r=[A[g] for g in sorted(A) if A[g]['meta']['task']=='math' or h(A[g])>=5 or len(A[g]['prompt_ids'])>=768];assert all(not x['hist'] and not x['actions'] for x in r)
    q=[x for x in r if None not in Q.sim('K8',len(x['prompt_ids']),len(x['prompt_ids'])+CAP,M).values()];print('hard panel',len(r),'fit',len(q));return q
def parts(a): return sorted(os.path.basename(f)[:-5] for f in glob.glob(R+f'bd13{a}_0?.json'))
def nat(a):
    for n in parts(a):
        f=E+n[1:]+'.jsonl';open(f+'.info.json');S={x['group']:x for x in rd(n)['rows']};G={r['group']:r for r in Q.slim(f)};assert set(G)==set(S),n
        for g in S: yield S[g],G[g]
if __name__=='__main__':
    cmd,arms=sys.argv[1],sys.argv[2:];assert cmd in('go','end','force','check') and arms and set(arms)<=set(PL)
    for a in arms:
        if cmd=='go':
            r=items(a);s=PL[a][2];N=-(-len(r)//80);bad=[x['group'] for x in r if None in Q.sim(s,len(x['prompt_ids']),len(x['prompt_ids'])+CAP,M).values()];assert not bad
            for k in range(N): out(a,f'bd13{a}_{k:02d}',[dict(x,rid=x['group']+'_'+a,sched=[[1,['rsr']]],t_b=1,after='free',n_end=CAP,meta=dict(x['meta'],arm='d13'+a,j='LzO',M=M,last=len(x['prompt_ids'])+CAP)) for x in r[k::N]])
        elif cmd=='check':
            import numpy as np
            for n in parts(a):
                q={k:v for k,v in np.load(E+n[1:]+'.jsonl.j107.npz').items()};rows=rd(n)['rows']
                for i,x in enumerate(rows):
                    p=len(x['prompt_ids']);la=int(q['last'][i]);S=Q.sim(PL[a][2],p,la,M)
                    for t in range(p+1,la+1): assert q['ledger'][i,t]==S[t][2] and q['n2'][i,t]==S[t][1],(n,x['rid'],t)
                print(n,'ledger and 2-bit blocks equal the formula at every token PASS')
        elif cmd=='end':
            o=[]
            for x,r in nat(a):
                h=list(r['gen']);assert r['stopped'] or len(h)==CAP
                if not r['stopped'] or TE in h: continue
                assert h[-1] in(248046,248044);h[-1]=TE;x.update(rid=x['group']+'_'+a+'e',hist=h,t_b=len(h),after='free');o.append(x)
            print(a,len(o),'ended inside the thinking');o and out(a,f'e35_d13{a}',o)
        else:
            from transformers import AutoTokenizer
            T=AutoTokenizer.from_pretrained(Q.A+'models/q35_4b_w4awqclipstd_bf16');o=[];tail=lambda m:[TE]+T.encode('\n\n{\n    "reasoning": "As worked out above.",\n    "solution": {\n        "House 1": {\n            "'+m['gold']['header'][1]+'": "',add_special_tokens=False)
            for x,r in nat(a):
                g=r['gen'];assert r['seed']==x['seed']
                if len(g)<=T0 or TE in g[:T0]: continue
                z=x['meta']['task']=='zebra';h=g[:T0]+(tail(x['meta']) if z else X);x.update(rid=x['group']+'@d13'+a,hist=h,t_b=len(h),n_end=T0+800 if z else len(h)+64,after='free');x['meta'].update(t0=T0,arm85='d13'+a);o.append(x)
            N=-(-len(o)//100);print(a,'forced',len(o));[out(a,f'd113_{a}_{i}',o[i::N]) for i in range(N)]
