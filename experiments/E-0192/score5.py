"""score4.py: step 4 (plan.md + amendment): WC / HC = overshoot removed (u2), LHU = exact + residual law of HX1017_ou, LH = exact + deployed law. score2.py (E-0192, from E-0191/code/score17c.py): free runs (plan.md + amendment p13). closed (</think> by 16,384; 200 prompts x 2 seeds) and right / wrong finished (160 maths prompts); prompt bootstrap. WX - W5S, HX - HX1017, gap change = (WX - W5S) - (HX - HX1017); arms used only with both seed sets"""
import json,os,sys,re,numpy as np
X='/SSD/actquant_rloop/work/rloop/experiments'; sys.argv=['x','0']; q=open(X+'/E-0191/code/acc191.py').read(); exec(q[q.index('import json, os'):q.index("for a in ('EE'")])
C=X+'/E-0191/calls/c_out/'; F=dict(EX='out/d/EE_%d.jsonl',W5S='out/d/W5S_%d.jsonl',HX1017='out/d/RSR_%d.jsonl',DB7='out/d/DBR_%d.jsonl',WU=C+'W5S_ou_%d.jsonl',HU=C+'HX1017_ou_%d.jsonl',DU=C+'DB7_u1_%d.jsonl',N8=C+'DB7N8_%d.jsonl',H8=C+'DB7H8_%d.jsonl',WC=C+'W5S_u2_%d.jsonl',HC=C+'HX1017_u2_%d.jsonl',LH='../E-0191/out/f/fLH_%d.jsonl',LHU='../E-0191/out/f/fLHU_%d.jsonl',**{a:f'../E-0191/out/f/f{a}_%d.jsonl' for a in ('LD','LDa','LDb','LHa','LUa','LU2')}); Z={}; L={}
def one(x):
    a,f,k=x; o=[]
    for r in map(json.loads,open(f%k)):
        g=r['gen']; c=248069 in g; m=r['meta']['item'] in G; ok=c and m and r['stopped'] and right(T.decode(g,skip_special_tokens=False).split('</think>')[-1],G[r['meta']['item']]); u=np.array(g[-4096:]); rep=len(set(zip(*[u[i:] for i in range(20)])))/max(len(u)-19,1); o.append((r['group'],(100.*c,100.*ok if m else np.nan,100.*(c and not ok) if m else np.nan,len(g),100.*(rep<.3))))
    return a,o
from multiprocessing import Pool
F={a:f for a,f in F.items() if all(os.path.exists(f%k) and (a in ('EX','W5S','HX1017','DB7') or os.path.exists((f%k)+'.info.json')) for k in (0,1))}
with Pool(8) as p_:
    for a,o_ in p_.imap(one,[(a,f,k) for a,f in F.items() for k in (0,1)]):
        for g_,v_ in o_: Z.setdefault(a,{}).setdefault(g_,[]).append(v_)
A=list(Z); P=sorted(set.intersection(*[set(Z[a]) for a in A])); M={a:np.array([np.mean(Z[a][p],0) for p in P]) for a in A}; rng=np.random.default_rng(0); B=rng.integers(0,len(P),(4000,len(P))); N=('closed','right','wrong finished','tokens','looping tail'); o=dict(prompts=len(P))
def ci(x): b=np.nanmean(x[B],1); return [round(float(v),1) for v in (np.nanmean(x),*np.percentile(b,[2.5,97.5]))]
for a in A: o[a]={n:round(float(np.nanmean(M[a][:,i])),1) for i,n in enumerate(N)}; print(a,o[a])
D={f'{a} - {b}':(a,b) for a,b in (('WC','W5S'),('HC','HX1017'),('WC','WU'),('HC','HU'),('WC','EX'),('HC','EX'),('HC','WC'),('LHU','EX'),('LHU','LH'),('LH','EX'),('LD','EX'),('LDa','EX'),('LDb','EX'),('LHa','EX'),('LHa','LDa'),('DU','LDa'),('N8','DU'),('H8','DU'),('N8','EX'),('H8','EX'),('LU2','EX'),('H8','LU2'),('LDb','LD'),('HC','LHa'),('LUa','EX'),('LUa','LHU'),('LDa','LD'),('DU','DB7'),('DU','EX'),('HX1017','W5S')) if a in A and b in A}
for k,(a,b) in D.items(): o[k]={n:ci(M[a][:,i]-M[b][:,i]) for i,n in enumerate(N)}; print(k,o[k])
if 'WC' in A: v=o['WC - W5S']; o['W5S cause']='STANDS' if v['closed'][0]>=6.5 and v['closed'][1]>0 and v['right'][0]>=0 else 'FALLS' if v['closed'][2]<6.5 else 'open'; print('W5S cause',o['W5S cause'])
if {'WC','HC'}<=set(A):
    g={n:ci(M['WC'][:,i]-M['W5S'][:,i]-M['HC'][:,i]+M['HX1017'][:,i]) for i,n in enumerate(N)}; o['gap change']=g; ok=min(o['WC']['closed'],o['HC']['closed'])>=o['EX']['closed']-6; o['plan difference']='CAUSE' if abs(o['HC - WC']['closed'][0])<=8.2 and g['closed'][1]>0 and ok else 'VOID: an arm fell below exact - 6' if not ok else 'NOT SHOWN'; print('gap change',g,o['plan difference'])
if {'LHU','HC','HU'}<=set(A): v=o['LHU - EX']['closed']; o['step 4']='OVER-UPDATING' if v[0]>=5 and v[1]>0 and o['HC - HU']['closed'][0]<=-3 else 'REPAIR, NOT OVER-UPDATING' if v[2]<5 and o['HC']['closed']>=50 else 'MIXED'; print('step 4',o['step 4'])
if 'DU' in A: v=o['DU - DB7']['closed']; o['DB7 cause']='SAME, check its text' if v[0]>=5 and v[1]>0 else 'ANOTHER' if v[2]<5 else 'open'; print('DB7 cause',o['DB7 cause'])
if 'LDa' in A: v=o['LDa - EX']['closed']; o['step 5']='OLD CONTENT IS SUFFICIENT' if v[0]<=-5 and v[2]<0 else 'NOT' if v[1]>-5 else 'open'; print('step 5',o['step 5'])
if {'N8','H8'}<=set(A): v,h=o['N8 - DU']['closed'],o['H8 - EX']['closed']; o['step 6']='2-BIT HEADS' if v[0]>=5.4 and v[1]>0 and h[0]<=-5 and h[2]<0 else 'OTHER HEADS' if v[2]<5.4 and h[1]>-5 else 'BOTH or interaction'; print('step 6',o['step 6'])
if 'LU2' in A: v=o['LU2 - EX']['closed']; o['step 7']='SYSTEMATIC' if v[0]<=-5 and v[2]<0 else 'FLUCTUATING' if v[1]>-5 else 'open'; print('step 7',o['step 7'])
if 'LUa' in A: v=o['LUa - EX']['closed']; o['step 5b']='FORGETTING SUFFICES' if v[0]>=6.5 and v[1]>0 else 'UPDATES NEEDED' if v[2]<6.5 else 'open'; print('step 5b',o['step 5b'])
if {'LDa','LHa'}<=set(A): v=o['LHa - LDa']['closed']; o['heads']='DIFFERENT HEADS MATTER' if v[0]>=5 and v[1]>0 else 'not shown'; print('heads',o['heads'])
json.dump(o,open(X+'/E-0192/results_step45.json','w'),indent=1)
