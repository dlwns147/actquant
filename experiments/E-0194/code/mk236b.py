"""mk236b.py [DRY] (host): step 236 (b), THE PLAN TEST at equal bytes, after fit236.npz, before any output of its own. 40 whole texts of step 235 (never in the fit), 5 a batch x 19 rows, specs q179c50V_n1 .. n8 (k235.sh): R; four choices of state heads and widths at 2, 4, 6, 8 MB freed (of 8.85 possible): X = greedy down the hull of X's own price, H = the same greedy with the new price, L = the same with prices by layer, quarter and width only (no head: 'protect early layers'), G = GGA+PW's published DP at those bytes; and XJ, HJ = what the full queue (state + KV) of X and of H holds at token 12,288 of cap .50
Rule: mk236.py's docstring (H against X: >= 20 % lower paired KL at two budgets or more, interval below 0, none higher). Beside it: H against L (does a head's own price matter?) and G"""
import json,sys,numpy as np,sched179 as S;D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';SP=D+'E-0191/specs/q179c50V_';DRY=len(sys.argv)>1
x,_=S.load(S.O+'p179h_k1');xs,xk=map(np.asarray,S.prices(x,np.arange(32)));Z=np.load('../fit236.npz');f=lambda a:np.c_[a[:,::-1],np.zeros(768)];Q={'X':(xs,xk),'H':(f(Z['state']),np.diff(np.c_[np.zeros(64),Z['kv']],axis=1)),'L':(f(Z['lstate']),np.diff(np.c_[np.zeros(64),Z['lkv']],axis=1))};ok=np.ones((768,5),bool);W=np.array(S.W)
def cut(st,F):
    H=[S.hull(st[i],ok[i]) for i in range(768)];E=sorted((((st[i,b]-st[i,a])/(S.B[a]-S.B[b]),n,i,a,b) for i in range(768) for n,(a,b) in enumerate(H[i])));c=np.full(768,4);g=0
    for r,n,i,a,b in E:
        d=S.B[a]-S.B[b]
        if g+d<=F and c[i]==a: c[i]=b;g+=d
    return W[c],g
P={}
for F in(2,4,6,8):
    for a in 'XHL': P[f'{a}{F}'],g=cut(Q[a][0],F*1e6);print(a,F,int(g),'layers 0-5, 6-17, 18-23 mean bit',[P[f'{a}{F}'][i:j].mean().round(2) for i,j in((0,192),(192,576),(576,768))])
    P[f'G{F}']=np.array(S.gga(int(S.UB-F*1e6)));print('G',F,int(S.UB-96-S.B[np.searchsorted(W,P[f'G{F}'])].sum()))
    print('  heads whose width differs, X-H, L-H, G-H:',[int((P[f'{a}{F}']!=P[f'H{F}']).sum()) for a in 'XLG'])
KV={}
for a in 'XH':
    p=1024;E,e=S.solve('Q',S.cap(.5,'N8',p),p,12288,*Q[a],ok,0);s=np.full(768,8);k=np.full(64,4)
    for n,q,i,w in E: (s if q=='s' else k)[i]=w
    P[a+'J']=s;KV[a+'J']=k;print(a+'J held to',e-p,'state widths',{int(w):int((s==w).sum()) for w in W},'KV',{w:int((k==w).sum()) for w in(4,3,2)},'first cut',E[0][0]-p,'layers 0-5, 18-23',s[:192].mean().round(2),s[576:].mean().round(2))
T={}
for k in range(1,9):
    for r in json.load(open(SP+f'k{k}.json'))['rows']:
        if r['meta']['ref']: T[r['group']]=r
        elif r['group'] not in T or 't0' not in T[r['group']]['meta']: T.setdefault(r['group'],r)
        if '_234A' in r['rid']: T.setdefault(('t',r['group']),r['meta']['tab'][0][0])
t0={k[1]:v for k,v in T.items() if isinstance(k,tuple)};T={k:v for k,v in T.items() if not isinstance(k,tuple)};g=np.random.default_rng(2362).permutation(sorted(T))[:40].tolist();g.sort(key=lambda q:-T[q]['n_end']);h0={a:b for a,b in json.load(open(SP+'k1.json')).items() if a not in('rows','mf')}
for b in range(8):
    R=[]
    for n,q in enumerate(g[b::8]):
        x=T[q];p=len(x['prompt_ids']);N=x['n_end'];last=(p+N-1)//128*128;assert x['meta']['ref']==1 and t0[q]<last
        for a in ['R',*P]:
            E={}
            if a!='R': E[t0[q]]=dict(v=[[int(w),8,np.where(P[a]==w)[0].tolist()] for w in(6,4,3,2) if (P[a]==w).any()],**({'l':[['KV'[u//32],u%32//4,u%4,int(KV[a][u])] for u in range(64) if KV[a][u]<4]} if a in KV else {}))
            if a not in KV: E.setdefault(last,{})['l']=[['K',0,0,3]]
            R.append(dict(x,rid=f'{q}_236{a}#1',meta=dict(x['meta'],tab=[[t,E[t]] for t in sorted(E)],last=p+N,arm='s236'+a,by='step 236b',ref=int(a=='R'),len0=N+n/1000)))
    if not DRY: json.dump(dict(h0,mf=len(R),rows=R),open(SP+f'n{b+1}.json','w'))
    print('n%d'%(b+1),len(R),[r['n_end'] for r in R[::19]])
