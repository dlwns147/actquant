"""score194.py: steps 1-3 of plan.md; run from /SSD/actquant_rloop/E-0190. closed / right / wrong finished / tokens per prompt (mean of two seeds), prompt bootstrap. Step 1 only if the replay check holds"""
import json,os,sys,numpy as np
X='/SSD/actquant_rloop/work/rloop/experiments'; sys.argv=['x','0']; q=open(X+'/E-0191/code/acc191.py').read(); exec(q[q.index('import json, os'):q.index("for a in ('EE'")])
Fd='../E-0191/out/f/';Q=X+'/E-0191/calls/c_out/';F=dict(EX='out/d/EE_%d.jsonl',KX=Fd+'fKX_%d.jsonl',KZ=Fd+'fKZ_%d.jsonl',KO=Fd+'fKO_%d.jsonl',KC=Fd+'fKC_%d.jsonl',KF=Fd+'fKF_%d.jsonl',KS=Fd+'fKS_%d.jsonl',K5=Fd+'fK5_%d.jsonl',KN=Fd+'fKN_%d.jsonl',F1R=Fd+'fF1R_%d.jsonl',F0=Fd+'fF0_%d.jsonl',S0=Fd+'fS0_%d.jsonl',F1=Fd+'fF1_%d.jsonl',LMa0=Fd+'fLMa0_%d.jsonl',LVa0=Fd+'fLVa0_%d.jsonl',LMar=Fd+'fLMar_%d.jsonl',LMau=Fd+'fLMau_%d.jsonl',LDa=Fd+'fLDa_%d.jsonl',LHa=Fd+'fLHa_%d.jsonl',LUa=Fd+'fLUa_%d.jsonl',LDo=Fd+'fLDo_%d.jsonl',LDp=Fd+'fLDp_%d.jsonl',LP=Fd+'fLP%d_%d.jsonl',LDf=Fd+'fLDf_%d.jsonl',T1=Fd+'fT1_%d.jsonl',T21=Fd+'fT21_%d.jsonl',U1=Fd+'fU1_%d.jsonl',U21=Fd+'fU21_%d.jsonl',U76=Fd+'fU76_%d.jsonl',D1=Fd+'fD1_%d.jsonl',C9=Fd+'fC9_%d.jsonl',LC9=Fd+'fLC9_%d.jsonl',LC9a=Fd+'fLC9a_%d.jsonl',LC9v=Fd+'fLC9v_%d.jsonl',K2=Fd+'fK2_%d.jsonl',HET=Fd+'fHET_%d.jsonl',HPT=Fd+'fHPT_%d.jsonl',D22=Fd+'fD22_%d.jsonl',D22c=Fd+'fD22c_%d.jsonl',C9u=Fd+'fC9u_%d.jsonl',HC=Q+'HX1017_u2_%d.jsonl',WC=Q+'W5S_u2_%d.jsonl',LH=Fd+'fLH_%d.jsonl',LD=Fd+'fLD_%d.jsonl',D9=Fd+'fD9_%d.jsonl',A9=Fd+'fA9_%d.jsonl',B9=Fd+'fB9_%d.jsonl',H1=Fd+'fH1_%d.jsonl',DBR='out/d/DBR_%d.jsonl',RSR='out/d/RSR_%d.jsonl',HG7='out/d/HG7_%d.jsonl',W5S='out/d/W5S_%d.jsonl',LHf=Fd+'fLHf_%d.jsonl',L3=Fd+'fL3_%d.jsonl',DU=Q+'DB7_u1_%d.jsonl',N8=Q+'DB7N8_%d.jsonl',N84=Q+'DB7N84_%d.jsonl',N407=Q+'DB7N407_%d.jsonl');L22=Fd+'fL22_%d.jsonl';F['L22']=L22;F['S77']=Fd+'fS77_%d.jsonl';F.update({n:Fd+'f'+n+'_%d.jsonl' for n in('D9u','E77','HF','DF','LPN','L00','LP4','C9v','C9t')});fn=lambda a,k:F[a]%((k,k) if a=='LP' else k)
WANT=os.environ.get('ARMS','').split()
def parts(a,k):
    f=fn(a,k);h=[f[:-6]+x+'.jsonl' for x in 'ab'];return h if not os.path.exists(f) and all(os.path.exists(x+'.info.json') for x in h) else [f]

def val(r,g=None):
    g=g or r['gen'];c=248069 in g;m=r['meta']['item'] in G;ok=c and m and r['stopped'] and right(T.decode(g,skip_special_tokens=False).split('</think>')[-1],G[r['meta']['item']]);return (100.*c,100.*ok if m else np.nan,100.*(c and not ok) if m else np.nan,float(len(g)))
def one(x):
    a,k=x;fs=parts(a,k);c=f'/SSD/actquant_rloop/E-0194/cache/{a}_{k}_{int(sum(os.path.getmtime(f) for f in fs))}.json'
    if WANT and os.path.exists(c): return a,k,{g:(tuple(np.nan if q is None else q for q in v),None) for g,v in json.load(open(c)).items()}
    if WANT:
        o={}
        for f in fs:
            for l in open(f):
                i=l.index('"st": [');e=l.rindex('"stopped"');r=json.loads(l[:i]+l[e:]);o[r['group']]=(val(r),None)
        json.dump({g:[None if q!=q else q for q in v[0]] for g,v in o.items()},open(c,'w'));return a,k,o
    return a,k,{r['group']:(val(r),[s for s in r['st']] if a in('EX','LUa') else None) for r in map(json.loads,open(fn(a,k)))}
def frc(a):
    S={x['rid']:x for x in json.load(open(f'../E-0191/specs/g_{a}.json'))['rows']};return a,{(r['group'],S[r['rid']]['meta']['rep']):(val(r),r['st'],S[r['rid']]['t_b'],r['stopped']) for r in map(json.loads,open(Fd+f'g_{a}.jsonl'))}
from multiprocessing import Pool
ok=lambda f:os.path.exists(f) and (os.path.exists(f+'.info.json') or 'out/d/' in f)
J=[(a,k) for a in F if (not WANT or a in WANT) and all(ok(parts(a,k)[0]) for k in(0,1)) for k in(0,1)];GF=[a for a in('EX','LUa') if not WANT and ok(Fd+f'g_{a}.jsonl')];Z={}
with Pool(8) as p:
    r1=p.map_async(one,J,1);r2=p.map_async(frc,GF,1)
    for a,k,o in r1.get(): Z.setdefault(a,{})[k]=o
    FR=dict(r2.get())
P=sorted(set.intersection(*[set(z[0])&set(z[1]) for z in Z.values()]));M={a:np.array([np.mean([Z[a][k][p][0] for k in(0,1)],0) for p in P]) for a in Z};B=np.random.default_rng(0).integers(0,len(P),(4000,len(P)));N=('closed','right','wrong finished','tokens')
ci=lambda x:[round(float(v),1) for v in (np.nanmean(x),*np.percentile(np.nanmean(x[B],1),[2.5,97.5]))]
print('prompts',len(P));[print(a,dict(zip(N,np.nanmean(m,0).round(1).tolist()))) for a,m in M.items()]
for a,b in(('KX','LMa0'),('KZ','LMa0'),('KX','KZ'),('KO','EX'),('KX','KO'),('KX','KS'),('KC','LMa0'),('KF','LMa0'),('KS','LMa0'),('K5','LMa0'),('KN','LMa0'),('LVa0','KF'),('KF','K5'),('F1','F1R'),('F0','RSR'),('F0','DBR'),('F0','S0'),('S0','RSR'),('F1','RSR'),('F1','DBR'),('F1','F0'),('LVa0','LMa0'),('LC9v','LMar'),('LMar','LMa0'),('LC9v','LVa0'),('LMa0','LC9a'),('LMa0','LMau'),('LMar','LMau'),('LMau','LC9'),('LMau','C9'),('LMa0','EX'),('K2','EX'),('K2','S77'),('E77','K2'),('HET','HC'),('HPT','HC'),('HET','HPT'),('HET','RSR'),('LC9v','LC9a'),('LC9v','LC9'),('LC9v','C9v'),('LC9v','EX'),('C9v','C9'),('C9t','C9'),('C9u','C9v'),('C9u','C9t'),('C9u','D9u'),('D9u','D9'),('D9u','HC'),('E77','S77'),('E77','EX'),('HF','RSR'),('DF','DBR'),('HF','DF'),('S77','HF'),('LHa','L00'),('LPN','LC9a'),('LC9a','L00'),('LPN','LHa'),('LP4','LC9a'),('C9','D9'),('LH','LC9'),('LHa','LC9a'),('LC9a','LC9'),('LHa','LH'),('LC9a','EX'),('D22','DBR'),('D22','D22c'),('D22c','DBR'),('C9u','C9'),('C9u','RSR'),('HC','C9u'),('C9u','WC'),('RSR','D22'),('LC9','C9'),('LH','RSR'),('C9','RSR'),('D9','RSR'),('D9','DBR'),('A9','B9'),('A9','RSR'),('B9','RSR'),('A9','DBR'),('B9','DBR'),('U1','EX'),('U21','EX'),('U76','EX'),('L22','U21'),('S77','U76'),('T1','EX'),('T21','EX'),('L22','T1'),('L22','T21'),('D1','DBR'),('H1','RSR'),('RSR','DBR'),('HG7','DBR'),('HG7','RSR'),('RSR','EX'),('S77','EX'),('L22','S77'),('LDp','LDa'),('LDo','EX'),('LDp','EX'),('LHa','LDa'),('LUa','LP'),('LP','EX'),('LUa','EX'),('N84','DU'),('N407','DU'),('N8','DU'),('N84','N407'),('N8','N407'),('LDf','LDa'),('LHa','LHf'),('LHf','LDa'),('L3','EX'),('L22','EX'),('S77','EX'),('L22','S77'),('LDf','EX'),('LUa','L22'),('LUa','L3')):
    if a in M and b in M: print(a,'-',b,{n:ci(M[a][:,i]-M[b][:,i]) for i,n in enumerate(N)})
if all(a in M for a in('DU','N84','N407','N8')): m=M;print('4a interaction, (N8 - N407) - (N84 - DU)',{n:ci(m['N8'][:,i]-m['N407'][:,i]-m['N84'][:,i]+m['DU'][:,i]) for i,n in enumerate(N)})
if 'LDf' in M and 'LHf' in M: m=M;print('2 x 2: the 22 heads',{n:ci((m['LDf'][:,i]-m['LDa'][:,i]+m['LHa'][:,i]-m['LHf'][:,i])/2) for i,n in enumerate(N)},'the rest',{n:ci((m['LHf'][:,i]-m['LDa'][:,i]+m['LHa'][:,i]-m['LDf'][:,i])/2) for i,n in enumerate(N)})
jn=lambda t,x:print(t,{n:ci(x(i)) for i,n in enumerate(N)})
if all(a in M for a in('LMa0','LVa0','LMar','LC9v')): m=M;jn('STEP 38 forgetting, V - M',lambda i:(m['LVa0'][:,i]-m['LMa0'][:,i]+m['LC9v'][:,i]-m['LMar'][:,i])/2);jn('  writes, r - 0',lambda i:(m['LMar'][:,i]-m['LMa0'][:,i]+m['LC9v'][:,i]-m['LVa0'][:,i])/2)
if all(a in M for a in('C9u','C9v','C9t','C9')): m=M;jn('STEP 27 interaction',lambda i:m['C9u'][:,i]-m['C9v'][:,i]-m['C9t'][:,i]+m['C9'][:,i])
if all(a in M for a in('LHa','LC9a','LPN','L00')): m=M;jn('STEP 22 P (only HX1017 forgets)',lambda i:(m['LHa'][:,i]-m['L00'][:,i]+m['LPN'][:,i]-m['LC9a'][:,i])/2);jn('  N (only C9 forgets)',lambda i:(m['LC9a'][:,i]-m['L00'][:,i]+m['LPN'][:,i]-m['LHa'][:,i])/2);jn('  interaction',lambda i:m['LPN'][:,i]-m['LHa'][:,i]-m['LC9a'][:,i]+m['L00'][:,i])
if all(a in M for a in('HF','DF','RSR','DBR')):
    m=M;jn('STEP 23 change of the gap, (HF - DF) - (RSR - DBR)',lambda i:m['HF'][:,i]-m['DF'][:,i]-m['RSR'][:,i]+m['DBR'][:,i]);lo=lambda a:(lambda p:np.log(p/(1-p)))(np.append(m[a][B,0].mean(1),m[a][:,0].mean())/100);x=lo('HF')-lo('DF')-lo('RSR')+lo('DBR');print('  in log odds of closing',x[-1].round(2),np.percentile(x[:-1],[2.5,97.5]).round(2))
if all(a in M for a in('C9u','C9','HC','RSR')): m=M;jn('STEP 21 change of the gap, (C9u - C9) - (HC - RSR)',lambda i:m['C9u'][:,i]-m['C9'][:,i]-m['HC'][:,i]+m['RSR'][:,i])
if all(a in M for a in('LH','LHa','LC9','LC9a')):
    m=M;jn('STEP 19 total, LH - LC9',lambda i:m['LH'][:,i]-m['LC9'][:,i]);jn('  forgetting part, LHa - LC9a',lambda i:m['LHa'][:,i]-m['LC9a'][:,i]);jn('  rest (weak writes, interactions)',lambda i:(m['LC9a'][:,i]-m['LC9'][:,i])-(m['LHa'][:,i]-m['LH'][:,i]))
    f=m['LHa'][:,0]-m['LC9a'][:,0];t=m['LH'][:,0]-m['LC9'][:,0];b=f[B].mean(1)/t[B].mean(1);print('  share of forgetting in the closed gap',round(f.mean()/t.mean(),2),np.percentile(b,[2.5,97.5]).round(2),'over half in',round(float((b>.5).mean()),3),'of draws')
if len(FR)==2:
    V={}
    for a in FR:
        d=[];st=0
        for (g,k),(v,s,t,_) in FR[a].items():
            o=Z[a][k][g][1];x=np.array([z[0] for z in s[:14]],float);y=np.array([z[0] for z in o[t-17:t-3]],float);assert len(x)==len(y)==14;d.append(np.median(abs(x-y)))      # partner p2: st[0] of a free run is generated token 1; the replay saves from t_b - 16
        print('replay check',a,'rows',len(FR[a]),'median |difference| of the token log-probability over the 14 tokens before the close: median row',np.median(d).round(4),'worst row',np.max(d).round(4),'| forced right',sum(v[0][1]>0 for v in FR[a].values()),'not finished',sum(not v[3] for v in FR[a].values()))
        V[a]=np.array([np.mean([FR[a].get((p,k),Z[a][k][p])[0][1] for k in(0,1)]) for p in P])
    print('FORCED right',{a:round(float(np.nanmean(v)),1) for a,v in V.items()},'LUa - EX',ci(V['LUa']-V['EX']),'| natural',ci(M['LUa'][:,1]-M['EX'][:,1]))
