"""dec90.py (host): how much of DB7's loss against the exact state (right by 8,192) does each repair on record give back, on the items the original closes by 8,192 in both runs. Post hoc, records only."""
import os,json,numpy as np
s=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'len90.py')).read();import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): exec(s.replace('__file__',repr(os.path.abspath(__file__))))
rows=[]
for n in('DB7v','D22','DBX','DBX2','A2u','A2u2','HC','HC2','F1u','A2F','NA','NM','D9u','C9u'):
    try: P[n]=nat(n)
    except Exception as e: print('no full record',n,type(e).__name__)
print('base EE = exact state')
for nm,I in(('orig <=8192',[k for k in I0 if b(k)<=8192]),('orig 8192-16384',[k for k in I0 if 8192<b(k)<=16384])):
    e=V(('EE',),I);print('##',nm,len(I),'EE %.1f'%e.mean())
    for n in('DBR','RSR')+tuple(x for x in P if x not in('EE','DBR','RSR','RSR2','REF','REF2')): print('  %-5s %.1f  - EE %s'%(n,V((n,),I).mean(),q(c(V((n,),I)-e))))
