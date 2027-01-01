"""read410.py (host): step 410 from E-0194/b/rq410L_*.npz (long, verdict) and rq410_* (short, beside). Ratios and intervals = read377.table; frozen rule = mk410.py"""
import re,json,os,numpy as np,read377 as R
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/';A='KWLEVZ'
R.CODE.update(K='newest takes R u',W='only at a cut',L='oldest takes R u',E="all eight, R U'",V='newest, other side',Z='all eight, other side',B='E, never cut',P='plain')
def load(p):
    Z=[];I=[];N=None;miss=[]
    for i in range(8):
        f=f'{D}b/{p}_{i}.jsonl.kl.npz'
        if not os.path.exists(f): miss.append(f'{p}_{i}');continue
        z=np.load(f);N=json.loads(str(z['names'][0]));T=int(np.isfinite(z['wbar'][0]).sum());Z.append(z['kl'][0].astype(float)[:,:T]);I.append(str(z['rids'][0]))
    return Z,I,N,miss
res={}
for p,t in(('rq410L','LONG (verdict)'),('rq410','SHORT (beside)')):
    Z,I,N,miss=load(p);print('\n#####',t,'missing',miss or 'none')
    if not Z: continue
    ix={a:i for i,a in enumerate(N)};X=np.stack([z.sum(1) for z in Z]);dead=[a for a in N if not all(np.isfinite(z[ix[a]]).all() for z in Z)];print('not finite inside a text:',dead or 'none');print(I,[z.shape[1] for z in Z]);print('m nats a token',{a:round(1e3*X[:,ix[a]].sum()/sum(z.shape[1] for z in Z),3) for a in N})
    S=np.random.default_rng(0).multinomial(len(Z),[1/len(Z)]*len(Z),20000)@X;ok=lambda a:a not in dead
    res[p]=R.table('ARM / P/1',[(c,c+'/1','P/1') for c in A if ok(c+'/1')],X,S,ix)
    R.table('beside / P/1',[('P9','P/9','P/1'),('U','U/1','P/1'),('B','B/1','P/1')],X,S,ix);res[p+'9']=R.table('ARM / P/9 (published once in 9)',[(c,c+'/1','P/9') for c in A if ok(c+'/1')],X,S,ix);R.table('no cut at all: B / U',[('B/U','B/1','U/1')],X,S,ix)
    print('by quarter of the text, arm / P/1')
    for k in range(4): q=lambda a:sum(z[ix[a],z.shape[1]*k//4:z.shape[1]*(k+1)//4].sum() for z in Z);print('  ',k+1,{a:round(q(a)/q('P/1'),3) for a in N if a not in('exact','P/1')})
    for i in range(8):
        f=f'{D}b/rq377{"L" if "L" in p else ""}_{i}.jsonl.kl.npz'
        if os.path.exists(f) and i<len(Z) and not miss: z=np.load(f);M=json.loads(str(z['names'][0]));print('  P/1, P/9 here / step 377, text',i,[round(float(X[i,ix[a]]/np.nansum(z['kl'][0][M.index(a)].astype(float))),3) for a in('P/1','P/9')])
if 'rq410L' in res:
    L,Sx=res['rq410L'],res.get('rq410',{});G=[c for c in L if L[c][0]<=.9 and L[c][2]<1 and Sx.get(c,(9,))[0]<1];print('\nFROZEN RULE: pass =',G or 'NO ARM')
    print('told beside, no rule: arm / P/9',{c:round(v[0],3) for c,v in res['rq410L9'].items()})
C={}
for p in('rq410L','rq410'):
    for i in range(8):
        f=f'{D[:-7]}E-0191/logs/{p}_{i}.log'
        for m in re.finditer(r'\[hy410\] (\w+) (\S+) (\d) bit: caught newest right (\S+) newest left (\S+) eight right (\S+) eight left (\S+) \| kept (\S+) err (\S+)',open(f,errors='replace').read() if os.path.exists(f) else ''): C.setdefault((p,)+m.groups()[:3],[]).append([float(x) for x in m.groups()[3:]])
print('\ncaught: newest right, newest left, eight right, eight left | kept | error after / before; median of the texts (W under "write" and P, U: what it would be)')
for k,v in C.items():
    if k[2] in('P/1','K/1','E/1'): print('  ',*k,np.round(np.median(v,0),3).tolist())
