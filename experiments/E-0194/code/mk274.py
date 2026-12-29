"""mk274.py A|B (host): step 274 (partner p133): DOES X HOLD THE RIGHT KV UNITS while only a few can stay above 2 bit? Diagnosis on the counters, no candidate method
 Text: Z's own answers (nothing cut), given token by token; the prompt of a row = prompt + the first 4,600 new tokens, so 1,350 tokens are replayed (lines about 275 to 355). At the first block edge every row but R takes X's state widths of new token 5,005 (cap .50) and all KV goes to 2 bit but a named set, which stays at 3 bit (as in X there). Same bytes for sets of the same size
 A  one text a spec (q179c50V_y1 .. y8), 70 rows: R nothing cut; X0 no unit kept; X7 the seven X keeps; A3 all 64 at 3 bit; K3 the 32 K, V3 the 32 V; one unit alone x 64
 B  16 other texts, sets of SEVEN: X7, and the seven best single units of the 8 texts of A by recall damage (H7), best seven of K only (HK), of V only (HV), three random sets
READ (read274.py): KL(R || row) summed over the tokens of the number read back (left number, line right in the text, counter written before) ; all other tokens beside
FROZEN, 12-29 23:2x, before any output. G = (X7 - H7) / X0 of the recall KL on the 16 texts of B, bootstrap over texts
  ROOM if G >= .25 with lower end > 0: then a price from calibration texts that finds these units is the next question.   NONE if the upper end < .25: head / layer level is retired for the KV on this task.   else OPEN
  Stage B is not run if in A, choosing on four texts and adding up single units on the other four, both ways, the seven chosen gain < .10 of X0 more than X7's
Forecast (lead): X7 removes 15 % of X0's recall damage, H7 30 %, A3 80 %; K carries more than V; G = .15: OPEN or NONE"""
import json,sys,os,numpy as np
ARG=sys.argv[1:];sys.argv=sys.argv[:1];import sched273 as Q
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';SP=D+'E-0191/specs/';N0,N1=4600,1350;W=[6,4,3,2]
Mx=json.load(open(SP+'q179t69XH.json'))['rows'][0]['meta']['M'];E,end=Q.S.solve('Q',Mx,Q.p,12288,Q.st,Q.kv,Q.P.m,0);s=np.full(768,8);k=np.full(64,4)
for n,q,i,w in E:
    if n<=Q.p+5005: (s if q=='s' else k)[i]=w
X7=np.flatnonzero(k>2).tolist();assert len(X7)==7 and set(k.tolist())=={2,3},(X7,k)
nm=lambda u:f'{"KV"[u//32]}{u%32//4}.{u%4}'
def texts():
    o={}
    for l in open(D+'E-0194/b/q179t68Xz.jsonl'):
        r=json.loads(l)
        if len(r['gen'])>=N0+N1: o[r['group']]=r['gen']
    g=sorted(o);return o,[g[i] for i in np.random.default_rng(274).permutation(len(g))]
def spec(name,group,gen,sets,pr,h,base):
    p=len(pr)+N0;t=p//128*128+128;R=[]
    for a,keep in sets.items():
        l=[['KV'[u//32],u%32//4,u%4,3 if u in keep else 2] for u in range(64)] if a!='R' else [['K',0,0,3]]
        tab=[[t,dict(v=[[w,8,np.flatnonzero(s==w).tolist()] for w in W if (s==w).any()],l=l)]] if a!='R' else [[(p+N1-1)//128*128,dict(l=l)]]
        R.append(dict(base,rid=f'{group}_274{a}#1',group=group,prompt_ids=pr+gen[:N0],hist=gen[N0:N0+N1],t_b=N1,n_end=N1,meta=dict(base['meta'],item='counters|'+group,idx=int(group.split('_')[1]),task='cnt',label='step274',arm='s274'+a,by='step 274',tab=tab,last=p+N1,ref=int(a=='R'),len0=N1,keep=[nm(u) for u in keep] if len(keep)<9 else a)))
        for z in('gold','bin','level','subject'): R[-1]['meta'].pop(z,None)
    f=SP+f'q179c50V_{name}.json';j=json.dumps(dict(h,mf=len(R),rows=R));assert not os.path.exists(f) or open(f).read()==j;open(f,'w').write(j);print(name,group,len(R))
if __name__=='__main__':
    d=json.load(open(SP+'q179c50V_m1.json'));h={a:b for a,b in d.items() if a not in('rows','mf')};base=d['rows'][0];pr={r['group']:r['prompt_ids'] for r in json.load(open(SP+'q179t68Xz.json'))['rows']};o,g=texts();print(len(g),'texts long enough; X keeps',[nm(u) for u in X7],'state',{w:int((s==w).sum()) for w in(8,6,4,3,2)})
    if ARG[0]=='A':
        S=dict(R=[],X0=[],X7=X7,A3=range(64),K3=range(32),V3=range(32,64),**{f'u{u}':[u] for u in range(64)})
        for i in range(8): spec(f'y{i+1}',g[i],o[g[i]],S,pr[g[i]],h,base)
    else:
        B=json.load(open('../sel274.json'));rg=np.random.default_rng(2741);S=dict(R=[],X0=[],X7=X7,A3=range(64),H7=B['H7'],HK=B['HK'],HV=B['HV'],**{f'r{i}':rg.permutation(64)[:7].tolist() for i in range(3)})
        for i in range(8,24): spec(f'z{i-7}',g[i],o[g[i]],S,pr[g[i]],h,base)
