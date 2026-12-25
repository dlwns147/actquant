"""score100.py grade S59|G59... (container) | read (host): step 100 at 6.0 MB, frozen reading; score106.py's grading on arms S59 (our score), G59 (published cost), both compensated"""
import os
s=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'score106.py')).read()
for a,b in (("d6{a}","{a}"),("'d6'+a","a"),("d106","d100"),("ORD=('ST','SP','KO','JS','JP','PO','JA','KF')","ORD=('S59','G59')")): assert a in s,a;s=s.replace(a,b)
i=s.index("for a in N[:-2]:");j=s.index("PR=[",i);k=s.index('\n',j);s=s[:i]+"print(D['info']);PR=[('S59','G59'),('S59','HC'),('G59','HC')]"+s[k:]
i=s.index("g=lambda a,b:R.get(");s=s[:i]+"n,f=R['all','S59','G59'];print('FROZEN, 6.0 MB:','OUR SCORE WINS' if f[1]>0 else 'STOPPING ONLY' if n[1]>0 else 'NO CREDIT','| GROWS (enforced above the +2.8 of 7 MB):',f[0]>2.8)\n"
exec(compile(s,'score100','exec'))
