"""mk285.py [d] (host): STEP 285 = the REAL gradual queues replayed on given texts: X (bits only, its ledger bytes) against K (bits and kept key rows, 256 B page bytes; plan285.py), N4 and N8 at .50 and .60. The 40 texts of step 243, none among the 32 texts of X's prices or the 8 of the output errors. 5 texts x 9 rows a batch. KL against the reference row (nothing lowered)
FROZEN before any output, before the driver was built. Summed KL from the first step of either arm to the common end (min of text end, both reaches, class length), ratio K / X = exp of the mean log ratio over texts, 95 % interval by resampling texts
 GOES ON TO ANSWERS if at BOTH .50 cells the upper end is < 1.10 (its longer reach then costs nothing before X's end) and at both .60 cells the upper end is < 1.10 ; STRONG if besides the ratio is <= .85 with the interval below 1 at both .50 cells
 DEAD if at either .50 cell the lower end is > 1.10. Between: one repair of the cause, no second draw of prices. Told beside: K's KL a token after X's end, by 512 tokens after the first step, and the forecast (plan285.py) against the measured ratio"""
import json,sys,numpy as np,plan285 as Q;S=Q.S;D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';SP=D+'E-0191/specs/q179c50V_';DRY=len(sys.argv)>1;CELL=[(c,r) for c in('N4','N8') for r in(.5,.6)]
import functools
@functools.lru_cache(None)
def plan(a,r,cl,p):
    M=S.cap(r,cl,p);T=S.LIM[cl]
    if a=='X': E,g=S.solve('Q',M,p,T,Q.st,Q.kv,np.ones((768,5),bool),0);return [(n,k,i,(int(w),128) if k=='s' else int(w)) for n,k,i,w in E],g
    return Q.solve(M,p,T)[:2]
if __name__=='__main__':
    TX={}
    for b in range(1,9):
        J=json.load(open(SP+f'r{b}.json'))
        for y in J['rows']:
            if y['meta']['ref']: TX[y['group']]=y
    h0={a:b for a,b in J.items() if a not in('rows','mf')};g=sorted(TX,key=lambda z:-TX[z]['n_end']);assert len(g)==40
    cal=set(np.concatenate([np.load(S.O+f'p164h_s0_{q}.npz')['rids'] for q in S.P4.PARTS]).tolist());assert not cal&{q for z in g for q in(z,TX[z]['rid'])},'a price text';print('texts',len(g),'e.g.',g[:2],'price texts e.g.',sorted(cal)[:2]);info={}
    for b in range(8):
        O=[]
        for n,z in enumerate(g[b::8]):
            y=TX[z];p=len(y['prompt_ids']);L=y['n_end'];last=(p+L-1)//128*128
            for a,cl,r in[('R','',0)]+[(a,cl,r) for cl,r in CELL for a in 'XK']:
                E={};e=p+L;nm=a+(f'{cl}_{int(100*r)}' if cl else '')
                if cl:
                    ev,e=plan(a,r,cl,p);dd={}
                    for n_,k_,i,w in ev:
                        if n_<=min(last,p+S.LIM[cl]): dd.setdefault(n_,{'s':{},'k':{}})[k_][int(i)]=w
                    for n_,d in dd.items():
                        E[n_]={}
                        if d['s']: E[n_]['w']=[[*f,sorted(i for i,u in d['s'].items() if u==f)] for f in sorted(set(d['s'].values()),reverse=True)]
                        if d['k']: E[n_]['l']=[['KV'[u//32],u%32//4,u%4,w] for u,w in sorted(d['k'].items())]
                if not any('l' in e_ for e_ in E.values()): E.setdefault(last,{})['l']=[['K',0,0,3]]
                rid=f'{z}_285{nm}#1';info[rid]=[int(min(e-p,L)),sorted(E)[0]-p];O.append(dict(y,rid=rid,meta=dict(y['meta'],tab=[[t_,E[t_]] for t_ in sorted(E)],last=p+L,arm='s285'+nm,by='step 285',by285='page' if a=='K' else 'ledger',ref=int(a=='R'),len0=L+n/1000)))
        print('h285_%d'%(b+1),len(O),[(r['n_end'],[info[o['rid']][0] for o in O[i*9+1:i*9+9]]) for i,r in enumerate(O[::9])],flush=True)
        if not DRY: json.dump(dict(h0,by='ledger',mf=len(O),rows=O),open(SP+f'h285_{b+1}.json','x'))
    if not DRY: json.dump(info,open('../info285.json','w'))
