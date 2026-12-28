"""mk216.py (host): step 216. The ORIGINAL's own whole texts (BF16 weights, nothing compressed; panel140/ref_*.jsonl, N16 class), 32 maths + 32 puzzle items, one text each, 11,520 to 20,480 new tokens, ended by itself, given token by token under the REAL .50 N16 schedules, cap off. mean log p of the given tokens = - cross-entropy to the original, so arm - arm = the difference of KL(original || arm)
Why: step 213b took its texts from R (8-bit state), so an arm that is NEARER to the original than R was still charged for every step away from R (V, Q0 above all)
SPECS q179c50X_o, q179c50O_o, q179c50V_o, q179c50V_oR (nothing lowered), q179c50V_oq (V's k0 from the first token, nothing else), q179a50T_o (X's N16 table in T's driver). Rule: read216.py"""
import json,glob,random
A='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';SP=A+'E-0191/specs/';P=A+'E-0194/panel140/';rd=lambda n:json.load(open(SP+n+'.json'));T=24576
I={i['group']:i for i in json.load(open(P+'N16.json'))['items']};key=lambda p:(p//128,(p+T)//128);G={}
for f in sorted(glob.glob(P+'ref_*.jsonl')):
    for l in open(f):
        x=json.loads(l)
        if x['group'] in I and x['stopped'] and 11520<=len(x['gen'])<=20480 and x['gen'].count(248069)==1: G.setdefault(x['group'],[]).append(x)
S=[]
for t in('math','zebra'): v=sorted(g for g in G if I[g]['task']==t);random.Random(216).shuffle(v);S+=[min(G[g],key=lambda x:x['run']) for g in v[:32]];print(t,len(v),'items qualify')
B={x['group']:x for i in(0,1) for x in rd(f'q179c50X{i}')['rows']}
def make(name,head,tabs,a):
    H={k:v for k,v in rd(head).items() if k!='rows'};D={};o=[];far=0
    if a in('oR',): H['k0']=[8]*768
    if tabs:
        for i in(0,1):
            for x in rd(f'{tabs}{i}')['rows']: D.setdefault(key(len(x['prompt_ids'])),x['meta']['tab'])
    for q in S:
        x=B[q['group']];p=len(x['prompt_ids']);g=q['gen'];n=len(g);last=(p+n-1)//128*128
        if tabs:
            k=key(p)
            if k not in D: k=min(D,key=lambda z:(abs(z[0]-k[0]),abs(z[1]-k[1])));far+=1
            t=[e for e in D[k] if e[0]<=p+n-1]
            if not any('l' in e for _,e in t): t=t+[[last,{'l':[['K',0,0,3]]}]]
        else: t=[[last,{'l':[['K',0,0,3]]}]]
        m={k:v for k,v in x['meta'].items() if k not in('tab','by','price')};o.append(dict(x,rid=q['group']+'_216'+a,hist=g,t_b=n,n_end=n,meta=dict(m,arm='s216'+a,M=1<<40,last=p+n,tab=t,by='step 216')))
    json.dump(dict(H,mf=min(H['mf'],len(o)),rows=o),open(SP+name+'.json','w'));print(name,len(o),'rows, prompt blocks not matched',far,'; new tokens',min(len(x['hist']) for x in o),max(len(x['hist']) for x in o),'; first cut at',sorted(x['meta']['tab'][0][0]-len(x['prompt_ids']) for x in o)[::21])
make('q179c50V_oR','q179c50V0',None,'oR');make('q179c50X_o','q179c50X0','q179c50X','ox');make('q179c50O_o','q179c50O0','q179c50O','oo');make('q179c50V_o','q179c50V0','q179c50V','ov');make('q179c50V_oq','q179c50V0',None,'oq');make('q179a50T_o','q179a50T0','q179c50X','ot')
