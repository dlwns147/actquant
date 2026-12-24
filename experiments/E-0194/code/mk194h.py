"""mk194h.py: step 50 specs. One place of the answer: the token that closes the explanation string, '.\\",' (10152, goes on to the next field) or '.\\"' (1149, the comma is missing). DBX's own texts forced up to that place: all texts with 1149 there (broken) and 48 random right ones with 10152 (seed 0). Each text twice, forced on with either token: st[-1][0] = its log-probability. Arms DB (DBX codec), DBE (exact writes from </think> on), DBG (DBX, the added loss of old content off from </think> on), HCW (HC codec all along)"""
import json,random
R='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';TE=248069;B=R+'E-0194/b/';P={w['id']:w for w in map(json.loads,open(B+'results/pu_DBX_zebra.jsonl'))};S={r['group']:r for k in range(8) for r in json.load(open(R+f'E-0191/specs/bDBX_{k:02d}.json'))['rows']};G={r['group']:r['gen'] for k in range(8) for r in map(json.loads,open(B+f'DBX_{k:02d}.jsonl'))};I={0:[],1:[]};no=0
for k,p in sorted(P.items()):
    g=G[k]
    if p['hit_cap'] or TE not in g: continue
    t=g.index(TE)+1;c=[i for i in range(t,len(g)) if g[i] in(1149,10152) and g[i+1:i+2] in([198],[271],[262],[257],[256]) ];d=[i for i in range(t,len(g)) if g[i]==10152];e=[i for i in range(t,len(g)) if g[i]==1149 and i+1<len(g) and g[i+1]==198]
    if p['value']>0 and len(d)>=1: I[0].append((k,t,d[0]))
    elif p['value']<1 and e and not d: I[1].append((k,t,e[0]))
    else: no+=1
print('right with the comma token',len(I[0]),'broken with the bare token',len(I[1]),'neither',no,'distance from </think>',sorted(i-t for _,t,i in I[1]))
random.seed(0);U=[(*x,1) for x in I[1]]+[(*x,0) for x in random.sample([x for x in I[0] if x[1]<=9000],48)];Q={'DB':[],'EG':[],'HC':[]}
for k,t,i,b in U:
    for tok in(10152,1149):
        for arm,z in(('DB','DB'),('DBE','EG'),('DBG','EG'),('HCW','HC')):
            Q[z].append(dict(rid=f'{k}_{arm}_{tok}',group=k,prompt_ids=S[k]['prompt_ids'],hist=G[k][:i]+[tok],t_b=i+1,kind='Q',klref=None,actions=[],after='forced',seed=1,n_end=i+1,sched=[[1,['rsr']]]+([[t,['stopq@'+','.join(map(str,range(24)))]]] if arm=='DBE' else []),meta=dict(arm=arm,tok=tok,broken=b,pos=i-t,res='DBX',gate=int(arm in('DBE','DBG')))))
for z,q in Q.items(): json.dump(dict(plan='HX1017' if z=='HC' else 'DB7',rows=q),open(R+f'E-0191/specs/ansH_{z}.json','w'));print(z,len(q))
