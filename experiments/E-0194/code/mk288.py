"""mk288.py [d] (host): STEP 288 = step 285 again with the queue's row prices measured directly (step 287: s^2 / 2 of the rows, added to X's width price) in place of the ratio that step 286 refuted. Arm P = that queue, page bytes; X = step 285's rows (same engine, same 40 texts, given tokens). Row order = energy (rk285.npz). Same caps, same engine files
WHY this one repair: the direct prices order all seven one-cut damages of step 286, are off by one common factor (.41 to .58, X's own widths .45), and give back step 285's measured loss of the old queue (N4 .50 K / X 1.20 to 1.47 against 1.39; back287.py), which the old prices called a gain
FROZEN before any output, reading = read285.py ref (windows end at the reference's own cut), P / X summed KL to the common end, 40 texts:
 GOES ON TO ANSWERS (N4 .50 first, against X) if at both .50 cells the upper end is < 1.10 and at both .60 cells < 1.10 ; STRONG if the ratio is <= .85 with the interval below 1 at both .50 cells
 DEAD if at either .50 cell the lower end is > 1.10, or anything between: kept rows end here, no third price"""
import json,sys,io,contextlib,numpy as np
with contextlib.redirect_stdout(io.StringIO()): import read287 as R7
Q=R7.Q;S=Q.S;r7=R7.pr(0);DN=np.stack([Q.st[:,[2,3,4,6,8].index(b)]+r7[Q.ROWS.index(q)] for b,q in zip(Q.WB,Q.RR)],1);D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';SP=D+'E-0191/specs/q179c50V_';DRY=len(sys.argv)>1;CELL=[(c,r) for c in('N4','N8') for r in(.5,.6)]
import functools
@functools.lru_cache(None)
def plan(a,r,cl,p):
    M=S.cap(r,cl,p);T=S.LIM[cl]
    if a=='X': E,g=S.solve('Q',M,p,T,Q.st,Q.kv,np.ones((768,5),bool),0);return [(n,k,i,(int(w),128) if k=='s' else int(w)) for n,k,i,w in E],g
    return Q.solve(M,p,T,D=DN)[:2]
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
            for a,cl,r in[('R','',0)]+[(a,cl,r) for cl,r in CELL for a in 'P']:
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
                rid=f'{z}_288{nm}#1';info[rid]=[int(min(e-p,L)),sorted(E)[0]-p];O.append(dict(y,rid=rid,meta=dict(y['meta'],tab=[[t_,E[t_]] for t_ in sorted(E)],last=p+L,arm='s288'+nm,by='step 288',by285='page' if a=='P' else 'ledger',ref=int(a=='R'),len0=L+n/1000)))
        print('h285_p%d'%(b+1),len(O),[(r['n_end'],[info[o['rid']][0] for o in O[i*5+1:i*5+5]]) for i,r in enumerate(O[::5])],flush=True)
        if not DRY: json.dump(dict(h0,by='ledger',mf=len(O),rows=O),open(SP+f'h285_p{b+1}.json','x'))
    if not DRY: json.dump(info,open('../info288.json','w'))
