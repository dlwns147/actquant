"""mk138.py (host): step 138 specs, arms S (SPs) and D (LzO) of joint123.py on the 634 development items (rows and seeds of bd7KB), 16,384 tokens, one cap M; 14 parts, the same items in part k of every arm -> E-0191/specs/bd38ARM_kk"""
import json
S='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/';PB,WIN,B3,B2=6997856,8388608,851968,598016;CAP=16384;t=lambda n:max(0,(n-128)//128)
R=[x for k in range(8) for x in json.load(open(S+f'bd7KB_{k:02d}.json'))['rows']];P=[len(x['prompt_ids']) for x in R];assert len(R)==634==len({x['group'] for x in R}) and max(P)==1543;N=t(max(P)+CAP);M=PB+WIN+N*B2;print('cap',M,'blocks',N,'3-bit blocks that fit',(M-PB-WIN)//B3,'= tokens',128*((M-PB-WIN)//B3)+255);assert PB+WIN+B3*t(max(P)+128)<M
for a,j in(('S','SPs'),('D','LzO')):
    X=[dict(x,rid=x['group']+'_38'+a,sched=[[1,['rsr']]],t_b=1,hist=[],after='free',n_end=CAP,meta=dict(x['meta'],arm='d38'+a,j=j,M=M,last=len(x['prompt_ids'])+CAP)) for x in R]
    for k in range(14): json.dump(dict(plan='HX1017',cmp='HX1017_u2',mode='gen',pb=PB,kv2='signed',cvt='slope',rows=X[k::14]),open(S+f'bd38{a}_{k:02d}.json','w'))
    print(a,[len(X[k::14]) for k in range(14)])
