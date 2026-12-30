"""mk300g.py [d] (host, after read300a.py wrote fill_price.npz): STEP 300 b, REAL gradual queues on the 40 unseen texts of steps 243 / 301, N4 and N8 at .50, one batch a text group: R; X (each); F = X's own order under fill; G = the order of the SAME greedy search on prices taken under fill (fill_price.npz), written by fill. Names q179c50V_fG1..8
FROZEN before output (KL to the uncut model summed from X's first cut to the end, 40 texts paired):
 (1) the write rule: F / X <= .90 with the 95 % upper end below 1 at N4 AND N8 = fill goes into the method and on to the counters; else fill is a gain of held plans only and stops
 (2) the prices: G / F <= .97 with the upper end below 1 at N4 or N8 and not above 1 (interval) at the other = the new prices are the method's; else X's order stays with fill
 Forecast (lead): F / X .80 at N4, .80 at N8; G / F .97 at both, (2) fails by a hair"""
import json,sys,numpy as np,mk301 as M,sched179 as S;DRY=len(sys.argv)>1
z=np.load('../fill_price.npz');xs,xk=M.xs,M.xk;I0=json.load(open('../info301.json'));SP=M.SP;info={};memo={}
CNT=3840      # bytes under fill: pending count 1 B + dither counter 4 B a head, charged to F and G
def plan(cl,p,g):
    if (cl,p,g) not in memo: memo[cl,p,g]=M.solve(S.cap(.5,cl,p)-CNT,p,S.LIM[cl],*((z['st'],z['kv']) if g else (xs,xk)),None)
    return memo[cl,p,g]
def table(E,e,p,L,cl):
    """as mk243: steps of a token together, state heads as v entries, KV units as l entries"""
    last=(p+L-1)//128*128;dd={};T={}
    for n,k,i,w in E:
        if n<=min(last,p+S.LIM[cl]): dd.setdefault(n,{'s':{},'k':{}})[k][i]=int(w)
    for n,d in dd.items():
        T[n]={}
        if d['s']: T[n]['v']=[[w,8,sorted(int(i) for i,u in d['s'].items() if u==w)] for w in(6,4,3,2) if w in d['s'].values()]
        if d['k']: T[n]['l']=[['KV'[u//32],u%32//4,u%4,w] for u,w in sorted((int(u),w) for u,w in d['k'].items())]
    if not any('l' in e_ for e_ in T.values()): T.setdefault(last,{})['l']=[['K',0,0,3]]
    return [[n,T[n]] for n in sorted(T)]
for b in range(1,9):
    D=json.load(open(SP+f'v{b}.json'));O=[]
    for x in D['rows']:
        a=x['meta']['arm'][4:]
        if a not in('R','XN4_50','XN8_50'): continue
        A=[(a,'each',x['meta']['tab'],I0[x['rid']])]
        if a!='R':
            cl=a[1:3];p=len(x['prompt_ids']);L=x['n_end']
            if b==1 and not memo: E,e=M.solve(S.cap(.5,cl,p),p,S.LIM[cl],xs,xk,None);assert table(E,e,p,L,cl)==x['meta']['tab'],'X not rebuilt';print('X rebuilt from its prices: same table')
            
            for g in(0,1): E,e=plan(cl,p,g);t=table(E,e,p,L,cl);A.append(('FG'[g]+a[1:],'fill',t,[int(min(e-p,L)),t[0][0]-p]))
        for nm,r,t,i in A: rid=f"{x['group']}_300g{nm}#1";info[rid]=i;O.append(dict(x,rid=rid,meta=dict(x['meta'],wr=r,tab=t,**({'phase':'fold'} if r=='fill' else {}),**({'M':x['meta']['M']-CNT} if r=='fill' and 'M' in x['meta'] else {}),arm='s300g'+nm,by='step 300 b')))
    assert len(O)==35;print(b,len(O))
    if not DRY: json.dump(dict(D,driver='joint300',mf=35,rows=O),open(SP+f'fG{b}.json','x'))
if not DRY: json.dump(info,open('../info300g.json','x'))
