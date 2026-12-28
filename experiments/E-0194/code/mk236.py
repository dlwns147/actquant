"""mk236.py [SMOKE] (host): step 236 (a), round 9 (c170: all four models and the lead): PRICES FROM RANDOM JOINT CUTS. A row = the uncut model's own whole text (step 234's calibration puzzles and maths; none of step 235's), at token 2,048 a random set of state heads goes to random widths and a random set of KV heads (K or V) too; damage = summed KL(uncut || cut) to the end, uncut row in the same batch (refill235.py). 5 texts x 19 rows a batch: R and 18 masks; 16 batches, specs q179c50V_m1 .. m16
MASK of a row: share of heads lowered f ~ U(0,1) (1 row of 9: none, KV only), their widths by one Dirichlet(1,1,1,1) draw over 6, 4, 3, 2 bit; KV share ~ U(0,1) in 2 of 3 rows, else none, 3 or 2 bit by one uniform draw. No outcome used
FROZEN, 12-29 02:3x, before any output:
 FIT (fit236.py): damage / text scale = sum of prices >= 0; form and penalties chosen by left-out TEXTS of these rows only
 (1) transfer: predicts FK of the 17 sets of step 235 (other texts, never in the fit): Spearman >= .9 on all 17 and better than X's price; below .8 = DEAD
 (2) the plan test (mk236b.py): at equal bytes freed (2, 4, 6, 8 MB of state) the new price's set against X's, 40 texts of step 235: KEPT if paired FK is lower by >= 20 % at two of the four budgets or more with interval below 0, and at none higher; DEAD if < 10 % everywhere
Forecast (lead): transfer .93; FK -35 % at 2 to 4 MB, -15 % at 8 MB"""
import json,sys,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';SP=D+'E-0191/specs/q179c50V_';g={};X0={};h0=None;SM=len(sys.argv)>1
d=json.load(open(SP+'hR1.json'));h0={a:b for a,b in d.items() if a not in('rows','mf')}
for x in json.load(open(SP+'hA1.json'))['rows']: p=len(x['prompt_ids']);assert x['meta']['tab'][0][0]==(p+2048)//128*128+128
have=set(X0);TE=248069;ref={x['group']:x for x in d['rows']}
for s in '12':
    for l in open(D+f'E-0194/b/q179c50V_hR{s}.jsonl'):
        x=json.loads(l);q=x['gen'];a=x['group']
        if a not in have and x['stopped'] and TE in q and 2560<len(q)<=12288: have.add(a);b=ref[a];p=len(b['prompt_ids']);X0[a]=dict(b,hist=q,t_b=len(q),n_end=len(q),meta=dict(b['meta'],ref=1));[X0[a]['meta'].pop(z,0) for z in('len1','len2')];g[a]=(p+2048)//128*128+128
Q=sorted(X0,key=lambda q:-X0[q]['n_end']);print(len(Q),'texts');rg=np.random.default_rng(236);Q=[Q[i] for i in sorted(rg.permutation(len(Q))[:80])]
def rows(q,n):
    x=X0[q];p=len(x['prompt_ids']);N=x['n_end'];last=(p+N-1)//128*128;t0=g[q];assert t0<last;R=[]
    for r in range(19):
        E={}
        if r:
            v=[];f=0 if r in(6,12) else rg.random();w=rg.dirichlet([1]*4);c=np.where(rg.random(768)<f,rg.choice([6,4,3,2],768,p=w),8);v=[[int(b),8,np.where(c==b)[0].tolist()] for b in(6,4,3,2) if (c==b).any()]
            fk=rg.random() if r%3 or not v else 0;wk=rg.random();k=np.where(rg.random(64)<fk,np.where(rg.random(64)<wk,2,3),4);l=[['KV'[u//32],u%32//4,u%4,int(k[u])] for u in range(64) if k[u]<4];E[t0]={**({'v':v} if v else {}),**({'l':l} if l else {})}
            if not E[t0]: del E[t0]
        if not any('l' in e for e in E.values()): E.setdefault(last,{})['l']=[['K',0,0,3]]
        m=dict(x['meta'],tab=[[t,E[t]] for t in sorted(E)],last=p+N,arm=f's236_{r}',by='step 236',ref=int(r==0),len0=N+n/1000);R.append(dict(x,rid=f'{q}_236r{r}#1',meta=m))
    return R
for b in range(1 if SM else 16):
    T=[Q[-1]] if SM else Q[b::16];R=[r for n,q in enumerate(T) for r in rows(q,n)];nm='m0' if SM else f'm{b+1}';json.dump(dict(h0,mf=len(R),rows=R),open(SP+nm+'.json','w'));print(nm,len(R),[r['n_end'] for r in R[::19]])
