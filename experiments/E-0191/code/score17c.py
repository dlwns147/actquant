"""score17c.py: step 17c free runs (plan.md + amendment p13). closed (</think> by 16,384; 200 prompts x 2 seeds) and right / wrong finished (160 maths prompts); prompt bootstrap. WX - W5S, HX - HX1017, gap change = (WX - W5S) - (HX - HX1017); arms used only with both seed sets"""
import json,os,sys,re,numpy as np
X='/SSD/actquant_rloop/work/rloop/experiments'; sys.argv=['x','0']; q=open(X+'/E-0191/code/acc191.py').read(); exec(q[q.index('import json, os'):q.index("for a in ('EE'")])
C=X+'/E-0191/calls/c_out/'; F=dict(EX='out/d/EE_%d.jsonl',W5S='out/d/W5S_%d.jsonl',HX1017='out/d/RSR_%d.jsonl',WX=C+'W5S_p2_%d.jsonl',HX=C+'HX1017_p2_%d.jsonl'); Z={}; L={}
for a,f in F.items():
    if not all(os.path.exists(f%k) and (a in ('EX','W5S','HX1017') or os.path.exists((f%k)+'.info.json')) for k in (0,1)): continue
    for k in (0,1):
        for r in map(json.loads,open(f%k)):
            g=r['gen']; c=248069 in g; m=r['meta']['item'] in G; ok=c and m and r['stopped'] and right(T.decode(g,skip_special_tokens=False).split('</think>')[-1],G[r['meta']['item']]); u=np.array(g[-4096:]); rep=len(set(zip(*[u[i:] for i in range(20)])))/max(len(u)-19,1)
            Z.setdefault(a,{}).setdefault(r['group'],[]).append((100.*c,100.*ok if m else np.nan,100.*(c and not ok) if m else np.nan,len(g),100.*(rep<.3)))
A=list(Z); P=sorted(set.intersection(*[set(Z[a]) for a in A])); M={a:np.array([np.mean(Z[a][p],0) for p in P]) for a in A}; rng=np.random.default_rng(0); B=rng.integers(0,len(P),(4000,len(P))); N=('closed','right','wrong finished','tokens','looping tail'); o=dict(prompts=len(P))
def ci(x): b=np.nanmean(x[B],1); return [round(float(v),1) for v in (np.nanmean(x),*np.percentile(b,[2.5,97.5]))]
for a in A: o[a]={n:round(float(np.nanmean(M[a][:,i])),1) for i,n in enumerate(N)}; print(a,o[a])
D={k:v for k,v in {'WX - W5S':('WX','W5S'),'HX - HX1017':('HX','HX1017'),'HX1017 - W5S':('HX1017','W5S'),'HX - WX':('HX','WX'),'WX - EX':('WX','EX'),'HX - EX':('HX','EX')}.items() if set(v)<=set(A)}
for k,(a,b) in D.items(): o[k]={n:ci(M[a][:,i]-M[b][:,i]) for i,n in enumerate(N)}; print(k,o[k])
if {'WX','HX'}<=set(A):
    g={n:ci(M['WX'][:,i]-M['W5S'][:,i]-M['HX'][:,i]+M['HX1017'][:,i]) for i,n in enumerate(N)}; o['gap change']=g; full=o['HX1017 - W5S']['closed'][0]; o['verdict']='GAP CLOSES' if g['closed'][0]>=full/2 and g['closed'][1]>0 else 'BOTH ALIKE' if o['WX - W5S']['closed'][1]>0 and o['HX - HX1017']['closed'][1]>0 else 'NO' if g['closed'][2]<full/2 else 'open'; print('gap change',g,o['verdict'])
if 'WX' in A: v=o['WX - W5S']; o['WX verdict']='RESCUE' if v['closed'][0]>=6.5 and v['closed'][1]>0 and v['right'][0]>=0 else 'NO RESCUE' if v['closed'][2]<6.5 else 'open'; print(o['WX verdict'])
json.dump(o,open(X+'/E-0191/results/step17c.json','w'),indent=1)
