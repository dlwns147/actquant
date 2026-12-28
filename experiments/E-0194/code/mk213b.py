"""mk213b.py (container): step 213, second part. The 64 given texts of mk213.py, first 11,136 tokens, under the REAL .50 N8 schedules: q179b50X_r (X), q179b50O_r, q179b50V_r (V, with its own k0), q179a50T_r, q179a50B_r (N8 tables in the drivers of T, B; the name is what k210.sh, k211.sh take), q179b50V_q (V's k0 from the first token, nothing else). Cap off; the table = that of an N8 row whose prompt fills the same blocks"""
import json
SP='/SSD/actquant_rloop/E-0191/specs/';L=11136;rd=lambda n:json.load(open(SP+n+'.json'))
R=rd('q179c50V_R')['rows'];T=12288;key=lambda p:(p//128,(p+T)//128)
def make(name,head,tabs,a):
    H={k:v for k,v in rd(head).items() if k!='rows'};D={}
    if tabs:
        for i in(0,1):
            for x in rd(f'{tabs}{i}')['rows']: D.setdefault(key(len(x['prompt_ids'])),x['meta']['tab'])
    o=[];far=0
    for x in R:
        p=len(x['prompt_ids']);last=(p+L-1)//128*128
        if tabs:
            k=key(p)
            if k not in D: k=min(D,key=lambda q:(abs(q[0]-k[0]),abs(q[1]-k[1])));far+=1
            t=[e for e in D[k] if e[0]<=p+L-1];assert any('l' in e for _,e in t)
        else: t=[[last,{'l':[['K',0,0,3]]}]]
        g=x['hist'][:L];o.append(dict(x,rid=x['rid'].rsplit('_',1)[0]+'_213'+a+x['rid'][-1],hist=g,t_b=L,n_end=L,meta=dict(x['meta'],arm='s213'+a,last=p+L,tab=t)))
    json.dump(dict(H,mf=len(o),rows=o),open(SP+name+'.json','w'));print(name,len(o),'rows; prompt blocks not matched',far,'; first cuts at new token',sorted({x['meta']['tab'][0][0]-len(x['prompt_ids']) for x in o})[::20])
make('q179b50X_r','q179b50X0','q179b50X','x5');make('q179b50O_r','q179b50O0','q179b50O','o5');make('q179b50V_r','q179b50V0','q179b50V','v5');make('q179a50T_r','q179a50T0','q179b50X','t5');make('q179a50B_r','q179a50B0','q179b50X','b5');make('q179b50V_q','q179b50V0',None,'q0')
