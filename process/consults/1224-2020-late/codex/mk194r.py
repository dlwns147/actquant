"""mk194r.py: step 58. Where in HX1017 is 'the solution still has to follow' protected? S2's texts (compensated F1 thinking, DB7v answer) forced up to the token that ends the explanation: '.",' (10152, goes on) or '.\"' (1149, the comma is missing; the object is then closed or broken). All texts with 1149 there + 60 random right ones (seed 0). Each forced with either token. Plans: DB (DB7, DB7_u2), HC (HX1017, HX1017_u2), DHx = DB with HX1017's widths and constants in layers of band x only (0: 0, 1: 1-10, 2: 11-15, 3: 16-23), HDx = the reverse (HC with DB7's in band x). Bytes of the mixed plans are not equal: diagnosis only. Container"""
import json,random,torch,copy,numpy as np
R='/SSD/actquant_rloop/';B=R+'E-0194/b/';C=R+'E-0191/out/coef/';L=lambda f:map(json.loads,open(f))
ld=lambda f:torch.load(R+f,weights_only=False,map_location='cpu');P=dict(DB=ld('E-0189/plans/DB7.pt'),HC=ld('E-0183/plans/HX1017.pt'));C2=R+'work/rloop/experiments/E-0191/calls/coef/';Z=dict(DB=dict(np.load(C2+'DB7_u2_cmp.npz')),HC=dict(np.load(C2+'HX1017_u2_cmp.npz')));assert all(Z['DB'][x]==Z['HC'][x] for x in('kap','tau'));K=sorted(P['DB']['plan']);assert K==sorted(P['HC']['plan']) and len(K)==24;BD=[range(0,1),range(1,11),range(11,16),range(16,24)];print({k:(v.shape if hasattr(v,'shape') and v.shape else str(v)) for k,v in Z['HC'].items()},{k:(v.shape if hasattr(v,'shape') and v.shape else str(v)) for k,v in Z['DB'].items()})
for b,o,nm in(('DB','HC','DH'),('HC','DB','HD')):
    for i,ls in enumerate(BD):
        p=copy.deepcopy(P[b]);z={k:v.copy() for k,v in Z[b].items()}
        for l in ls:
            p['plan'][K[l]]=copy.deepcopy(P[o]['plan'][K[l]])
            for x in('ah','bh','ch'): z[x][l]=Z[o][x][l]
        z['plan']=np.array(f'{nm}{i}');torch.save(p,R+f'E-0194/{nm}{i}.pt');np.savez(C+f'{nm}{i}_cmp.npz',**z)
S={};G={}
for i in range(4):
    S.update({r['group']:r for r in json.load(open(R+f'E-0191/specs/ansK_DB7vF1ub_{i}.json'))['rows']});G.update({r['group']:r for r in L(B+f'ansK_DB7vF1ub_{i}.jsonl')})
V={u['id']:u for u in L(B+'results/pu_S2_zebra.jsonl')};I={0:[],1:[]};no=0
for k in sorted(V):
    if k not in G or V[k]['hit_cap']: continue
    g=G[k]['gen'];t=S[k]['t_b'];d=[i for i in range(t,len(g)) if g[i]==10152];e=[i for i in range(t,len(g)-1) if g[i]==1149 and g[i+1]==198]
    if V[k]['value']>0 and d: I[0].append((k,t,d[0]))
    elif V[k]['value']<=0 and e and not d: I[1].append((k,t,e[-1]))
    elif V[k]['value']<=0: no+=1
random.seed(0);U=[(*x,1) for x in I[1]]+[(*x,0) for x in random.sample([x for x in I[0] if x[1]<=9000],60)];print('right with comma',len(I[0]),'broken with bare token',len(I[1]),'other wrong',no,'longest',max(x[2] for x in U))
Q=[dict(rid=f'{k}_{tok}',group=k,prompt_ids=S[k]['prompt_ids'],hist=G[k]['gen'][:i]+[tok],t_b=i+1,kind='Q',klref=None,actions=[],after='forced',seed=1,n_end=i+1,sched=[[1,['rsr']]],meta=dict(tok=tok,broken=b,pos=i-t)) for k,t,i,b in U for tok in(10152,1149)];json.dump(dict(plan='HX1017',rows=Q),open(R+'E-0191/specs/ansR.json','w'));print(len(Q),'rows a plan')
