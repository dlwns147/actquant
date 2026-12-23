"""score2.py (E-0192, from E-0191/code/score17c.py): free runs (plan.md + amendment p13). closed (</think> by 16,384; 200 prompts x 2 seeds) and right / wrong finished (160 maths prompts); prompt bootstrap. WX - W5S, HX - HX1017, gap change = (WX - W5S) - (HX - HX1017); arms used only with both seed sets"""
import json,os,sys,re,numpy as np
X='/SSD/actquant_rloop/work/rloop/experiments'; sys.argv=['x','0']; q=open(X+'/E-0191/code/acc191.py').read(); exec(q[q.index('import json, os'):q.index("for a in ('EE'")])
C=X+'/E-0191/calls/c_out/'; F=dict(EX='out/d/EE_%d.jsonl',W5S='out/d/W5S_%d.jsonl',HX1017='out/d/RSR_%d.jsonl',DB7='out/d/DBR_%d.jsonl',WU=C+'W5S_ou_%d.jsonl',HU=C+'HX1017_ou_%d.jsonl',DU=C+'DB7_u1_%d.jsonl'); Z={}; L={}
for a,f in F.items():
    if not all(os.path.exists(f%k) and (a in ('EX','W5S','HX1017','DB7') or os.path.exists((f%k)+'.info.json')) for k in (0,1)): continue
    for k in (0,1):
        for r in map(json.loads,open(f%k)):
            g=r['gen']; c=248069 in g; m=r['meta']['item'] in G; ok=c and m and r['stopped'] and right(T.decode(g,skip_special_tokens=False).split('</think>')[-1],G[r['meta']['item']]); u=np.array(g[-4096:]); rep=len(set(zip(*[u[i:] for i in range(20)])))/max(len(u)-19,1)
            Z.setdefault(a,{}).setdefault(r['group'],[]).append((100.*c,100.*ok if m else np.nan,100.*(c and not ok) if m else np.nan,len(g),100.*(rep<.3)))
A=list(Z); P=sorted(set.intersection(*[set(Z[a]) for a in A])); M={a:np.array([np.mean(Z[a][p],0) for p in P]) for a in A}; rng=np.random.default_rng(0); B=rng.integers(0,len(P),(4000,len(P))); N=('closed','right','wrong finished','tokens','looping tail'); o=dict(prompts=len(P))
def ci(x): b=np.nanmean(x[B],1); return [round(float(v),1) for v in (np.nanmean(x),*np.percentile(b,[2.5,97.5]))]
for a in A: o[a]={n:round(float(np.nanmean(M[a][:,i])),1) for i,n in enumerate(N)}; print(a,o[a])
D={f'{a} - {b}':(a,b) for a,b in (('WU','W5S'),('HU','HX1017'),('DU','DB7'),('WU','EX'),('HU','EX'),('DU','EX'),('HU','WU'),('HX1017','W5S'),('HX1017','DB7')) if a in A and b in A}
for k,(a,b) in D.items(): o[k]={n:ci(M[a][:,i]-M[b][:,i]) for i,n in enumerate(N)}; print(k,o[k])
if 'WU' in A: v=o['WU - W5S']; o['W5S cause']='CONFIRMED' if v['closed'][0]>=6.5 and v['closed'][1]>0 and v['right'][0]>=0 else 'NOT' if v['closed'][2]<6.5 else 'open'; print('W5S cause',o['W5S cause'])
if {'WU','HU'}<=set(A):
    g={n:ci(M['WU'][:,i]-M['W5S'][:,i]-M['HU'][:,i]+M['HX1017'][:,i]) for i,n in enumerate(N)}; o['gap change']=g; e=o['EX']['closed']; ok=min(o['WU']['closed'],o['HU']['closed'])>=e-6; o['plan difference']='CAUSE' if abs(o['HU - WU']['closed'][0])<=8.2 and g['closed'][1]>0 and ok else 'VOID: an arm fell below exact - 6' if not ok else 'NOT SHOWN'; print('gap change',g,o['plan difference'])
if 'DU' in A: v=o['DU - DB7']['closed']; o['DB7 cause']='SAME, check its text' if v[0]>=5 and v[1]>0 else 'ANOTHER' if v[2]<5 else 'open'; print('DB7 cause',o['DB7 cause'])
json.dump(o,open(X+'/E-0192/results_step2.json','w'),indent=1)
