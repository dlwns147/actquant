"""mk286.py [d] (host): STEP 286, diagnosis: why does the queue with kept rows lose (step 285) though one direct cut won (step 284)? One cut in the REAL engine at the first block from 2,048 new tokens on, KV left at 4 bit, KL over the 2,048 tokens after it; 20 texts of step 285, 5 a batch x 10 rows
 R | W X's end widths (p284) | K both, Kr its rows at 8 bit, Kb its bits with all rows (K63x of step 284) | E K's own early mix, N4 .50, 768 tokens after its first step; Er, Eb the same split | Er1 the rows of E in heads of the cheaper half by X's 2-bit price, Er2 in the dearer half
READ (written before output): K < W here -> the engine agrees with step 284 and the ROUTE or the time held is the cause; K > W -> the engine or the texts differ from step 284's script: same texts in both next. Kr against Kb: which part carries it. Forecasts beside each"""
import json,sys,numpy as np,plan285 as Q;S=Q.S;D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';SP=D+'E-0191/specs/q179c50V_'
z=np.load(S.O+'p284_sets.npz');nm=z['names'].tolist();g=lambda n:[(int(b),128 if r==128 else -int(r)) for b,r in zip(z['width'][nm.index(n)],z['basis'][nm.index(n)])]
M=S.cap(.5,'N4',300);E,_,_=Q.solve(M,300,5120);f=E[0][0];e=[(8,128)]*768
for n,k,i,w in E:
    if k=='s' and n<=f+768: e[i]=w
rows=lambda q:[(8,r) for _,r in q];bits=lambda q:[(b,128) for b,_ in q];cheap=Q.st[:,0]<np.median(Q.st[[i for i in range(768) if e[i][1]<128],0])
P=dict(R=[(8,128)]*768,W=g('W'),K=g('K63x'),Kr=rows(g('K63x')),Kb=bits(g('K63x')),E=e,Er=rows(e),Eb=bits(e),Er1=[(8,r) if c else (8,128) for (_,r),c in zip(e,cheap)],Er2=[(8,r) if not c else (8,128) for (_,r),c in zip(e,cheap)])
if __name__=='__main__':
    ix={(int(a),int(b)):i for i,(a,b) in enumerate(zip(Q.WB,Q.RR))}
    for n,q in P.items(): print(n,'forecast %.2f m nats a token'%(1e3*sum(Q.D[i,ix[u]] for i,u in enumerate(q))),'state bytes %.2f MB'%(sum(Q.LEDG[ix[u]] for u in q)/1e6),'heads with rows < 128:',sum(r<128 for _,r in q),'mean bits %.2f'%np.mean([b for b,_ in q]))
    if len(sys.argv)>1: sys.exit()
    for b in range(4):
        d=json.load(open(SP+f'h285_{b+1}.json'));O=[]
        for y in [y for y in d['rows'] if y['meta']['ref']]:
            p=len(y['prompt_ids']);n0=128*-(-(p+2048)//128);N=n0+2048+256-p;last=(p+N-1)//128*128
            for n,q in P.items():
                W=sorted({u for u in q if u!=(8,128)},reverse=True);t=([[n0,{'w':[[*u,[i for i,v in enumerate(q) if v==u]] for u in W]}]] if W else [])+[[last,{'l':[['K',0,0,3]]}]]
                O.append(dict(y,rid=f"{y['group']}_286{n}#1",hist=y['hist'][:N],t_b=min(N,y['t_b']),n_end=N,meta=dict(y['meta'],tab=t,last=p+N,arm='s286'+n,by='step 286',by285='ledger',ref=int(n=='R'),len0=N+len(O)/1000,cut=n0-p)))
        json.dump({**d,'mf':len(O),'rows':O},open(SP+f'h285_d{b+1}.json','x'));print(b+1,len(O))
