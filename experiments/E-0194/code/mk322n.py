"""mk322n.py (host): round i20, NATURAL ANSWERS on Nemotron-3-Nano-4B, ZebraLogic, cap .50 of the memory with nothing lowered at prompt + 12,288 (the original's puzzles: median 7,058 tokens, 90 % under 12.0K), eng322c.py: specs an322_ARM.json, ARM in J G2 PF P4 GS
Items: the puzzles of gate322_nemo4b without those of sets A, B (prices, single cuts), two seeds each, same seeds in all arms; U = uncompressed, the gate's own answers + an322_U.json (second seed, gate322.py). Text ends when everything is at its lowest width and the memory is full, or at 12,288.
FROZEN 12-31 06:0x before output: right % a row over all rows, not ended = wrong, bootstrap over items; J - best of (PF, P4, GS) with the interval above 0 = the lead carries to answers on a Mamba-2 hybrid; J - G2 told beside. Told with ended %, right among ended, and right at the rivals' own reach. Room = U - J"""
import json,numpy as np,sol322c as S
D=S.D;key='nemo4b';CAP=.5;T=12288;I=json.load(open(f'../info322_{key}.json'));g=S.geo('nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16');s,k,c=(x.mean(0) for x in S.rates([f'pr322b_{key}_{i}' for i in range(4)],I['B']));G=json.load(open(D+f'E-0191/specs/gate322_{key}.json'));u=set(I['A'])|set(I['B']);X=[r for r in G['rows'] if r['task']=='zebra' and r['rid'] not in u]
Q=S.queue(g,s,k,1.);QG=S.queue(g,c,0*k);A={a:[] for a in('J','G2','PF','P4','GS')};w4=S.gga(g,c,4);re={a:[] for a in A};M={}
for r in X:
    P=len(r['prompt_ids']);n=(P+T)//128
    if P not in M:
        cap=CAP*S.full(g,P+T);w=S.gga(g,c,0,cap-g['win']-n*g['A']*g['Hk']*sum(g['kb'][2]));J=S.plan(g,Q,P,T,cap);f=S.plan(g,Q,P,T,cap,w,True);p=dict(J=J,G2=S.follow(g,QG,J),PF=f,P4=S.plan(g,Q,P,T,cap,w4,True),GS=dict(f,kv=[[a,q,h,2] for a in range(g['A']) for q in(0,1) for h in range(g['Hk'])],ev=[]));assert max(S.check(g,q,P,T,cap) for q in p.values())<=0 and f['reach']==T;M[P]=(cap,p)
    cap,p=M[P]
    for a,q in p.items():
        re[a].append(q['reach'])
        for z in(0,1): A[a].append(dict(id=f"{r['rid']}#{z}",group=r['rid'],prompt_ids=r['prompt_ids'],seed=r['seed']+7919*z,max=T,cap=cap,plan={v:q[v] for v in('state','kv','ev','reach')}))
for a,R in A.items():
    with open(D+f'E-0191/specs/an322_{a}.json','x') as h: json.dump(dict(model='/dev/shm/aqrl_hyb/'+key,stop=G['stop'],samp=G['samp'],slots=48,rows=R),h)
    print(a,len(R),'rows, reach',min(re[a]),int(np.mean(re[a])),max(re[a]),'end',next(iter(M.values()))[1][a]['end'])
json.dump(dict(G,rows=[dict(r,seed=r['seed']+7919) for r in X]),open(D+'E-0191/specs/an322_U.json','x'))
