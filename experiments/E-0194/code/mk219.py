"""mk219.py (host): step 219, is a head's OWN half life the property that tells which state cuts help, early in a text and on CALIBRATION items? (joint round 4, c165: Codex, Gemini and the lead name this test or nearly this)
Items: pool140 outside N4, N8, N16 (competition maths train, generated logic puzzles), original's own texts of mean length 4,096 to 16,384: 100 + 100, one text each (run 1), still thinking at L0 = 2,048 new tokens. Then free, up to 8,192 more, no cap, KV 4 bit, state 8 bit; two continuations (seeds paired over arms)
  hR nothing   hA, hB, hC, hD: the first / second / third / last 192 heads by half life (feat217.npz, fastest first) to 2 bit at the fork, the rest stay 8
FROZEN (right = graded right and ended by itself; d = arm - hR; B = mean of the two tasks' d; items bootstrap):
  PROPERTY HOLDS   puzzles (hA + hB) - (hC + hD) lower end > 0
  EARLY CUT PAYS   some quarter has B > +3 with its lower end > 0 AND puzzles d >= 0; KILLED if no quarter has B > +3 with puzzles d >= 0; else OPEN
Forecast (12-28 18:2x): B hA +4, hB +7, hC 0, hD -10; puzzles hA +4, hB +4, hC -10, hD -30; maths +4, +10, +10, +10"""
import json,glob,collections,random,numpy as np
A='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';SP=A+'E-0191/specs/';D=A+'E-0194/panel140/';TE=248069;L0=2048;MORE=8192
pool={x['group']:x for x in map(json.loads,open(D+'pool140.jsonl'))};U=set()
for c in('N4','N8','N16'): U|={i['group'] for i in json.load(open(D+c+'.json'))['items']}
L=collections.defaultdict(list);H={}
for f in sorted(glob.glob(D+'ref_*.jsonl')):
    for l in open(f):
        x=json.loads(l);g=x['group']
        if g in U: continue
        L[g].append(len(x['gen']));H[g]=x['gen'][:L0] if x['run']==1 else H.get(g)
S=[]
for t in('math','zebra'):
    v=sorted(g for g in L if pool[g]['task']==t and 4096<=np.mean(L[g])<=16384 and H[g] and len(H[g])==L0 and TE not in H[g]);random.Random(219).shuffle(v);print(t,'qualify',len(v));S+=v[:100]
bench={x['meta']['item'] for a in('q179a50X0','q179b50X0','q179c50X0') for x in json.load(open(SP+a+'.json'))['rows']};assert not bench&{pool[g]['item'] for g in S}
T=json.load(open(SP+'q179c50V_fR1.json'));m0=T['rows'][0]['meta'];o=np.argsort(np.load(A+'E-0194/feat217.npz')['half'],kind='stable');Q=dict(hR=None,hA=o[:192],hB=o[192:384],hC=o[384:576],hD=o[576:])
hl=np.load(A+'E-0194/feat217.npz')['half'];print({k:np.round(np.percentile(hl[v],[0,50,100]),1).tolist() for k,v in Q.items() if v is not None})
for a,h in Q.items():
    for s in(1,2):
        R=[]
        for g in S:
            x=pool[g];p=len(x['prompt_ids']);n=L0+MORE;b0=-(-(p+L0)//128)*128;last=(p+n-1)//128*128;E={last:{'l':[['K',0,0,3]]}}
            if h is not None: E[b0]={'v':[[2,8,sorted(map(int,h))]]}
            m=dict(m0,item=x['item'],idx=x['idx'],task=x['task'],gold=x['gold'],level=x['level'],subject=x['subject'],bin='cal',len1=L[g][0],len2=L[g][-1],len0=float(np.mean(L[g])),arm='s219'+a,M=1<<40,last=p+n,tab=[[k,E[k]] for k in sorted(E)],by='step 219')
            R.append(dict(T['rows'][0],rid=f'{g}_219{a}#{s}',group=g,prompt_ids=x['prompt_ids'],hist=H[g],t_b=L0,seed=x['seed1']+7919*s,n_end=n,meta=m))
        R.sort(key=lambda r:r['rid']);json.dump(dict(T,mf=min(T['mf'],len(R)),rows=R),open(SP+f'q179c50V_{a}{s}.json','w'))
print(len(R),'rows a part; new text a row up to',MORE)
json.dump(dict(T,mf=6,rows=[dict(r,rid=r['rid']+'t',n_end=L0+256,meta=dict(r['meta'],last=len(r['prompt_ids'])+L0+256,tab=[r['meta']['tab'][0],[(len(r['prompt_ids'])+L0+255)//128*128,{'l':[['K',0,0,3]]}]])) for r in(R[0],R[1],R[2],R[-1],R[-2],R[-3])]),open(SP+'q179c50V_ht.json','w'))
