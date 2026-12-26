"""score117.py (host): step 117, frozen reading in plan.md, written before any output of its arms; measures of score114.py and roles of role114.py, arms I55 I57 H55 H57 beside I7, HXp"""
import io,contextlib,os,re,numpy as np
s=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'score114.py')).read();N_="N='HXu HXp I7 G7 G8 A2 A2p DBu DBp U4S'.split()";assert N_ in s
s=s.replace(N_,"N='HXp I7 I55 I57 H55 H57'.split()").replace("f'E-0194/b/t114_{a}_{i}.jsonl'","('E-0194/b/t117_%s_%d.jsonl' if a[1:] in('55','57') else 'E-0194/b/t114_%s_%d.jsonl')%(a,i)")
s=s[:s.index("if 'HXu' in D:")];exec(s);assert set(N)<=set(D),'arms missing'
r=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'role114.py')).read();r=r[r.index('RO=('):];r=r.replace('if a in("I7","G7") else ""','if a!="HXp" else ""');exec(r)
sl=lambda a:D[a][zb,5];p=lambda a,b:ci(sl(a)-sl(b));G=p('I7','HXp');print('slip, paired: I7 - HXp',s_(G) if 's_' in globals() else '%+.1f [%.1f, %.1f]'%G)
f=lambda v:'%+.1f [%.1f, %.1f]'%v
for a,b in(('I7','I55'),('I7','I57'),('I57','I55'),('H55','HXp'),('H57','HXp'),('H55','H57')): v=p(a,b);print(f'  {a} - {b} {f(v)} = {100*v[0]/G[0]:.0f} % of the gap')
x,y=p('I7','I55'),p('I7','I57');u,w=x[0]/G[0],y[0]/G[0];print('FROZEN:','THE 55 CARRY IT' if x[1]>0 and u>=.7 and w<u/2 else 'SPREAD' if .3<=u<=.7 and .3<=w<=.7 else 'OPEN')
print('close, thinking loss against exact:',{a:(round(D[a][:,1].mean(),2),round(D[a][:,0].mean(),1)) for a in D})
