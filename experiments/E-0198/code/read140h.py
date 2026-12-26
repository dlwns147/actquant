"""read140h.py [a|b|c] [1] (host; 1 = seed 1 alone): E-0194 step 140, arm H (4 > 3 > 2 bit) beside S O P (U). Written 12-27 before any output of H. Frozen rule of the lead's plan.md: HIGH START PAYS if H - O > 0 by its interval, NOT if its upper end < +1.5, else OPEN.
H (4 > 3 > 2) - O (3 > 2): the 4-bit phase, the prompt read at 4 bit and one more conversion. H - P: two whole methods (start 16 bit, unit, order, 3-bit step, 2-bit code all differ)"""
import sys,mk140h as X
s=open(X.L+'/'+('read140s.py' if '1' in sys.argv[2:] else 'read140.py')).read()
def sub(a,b):
    global s
    assert s.count(a)==1,a;s=s.replace(a,b)
sub("for a in 'SOPU':","for a in 'SOPUH':");sub("for x,y in('OS','PS','OP','UO','UP','US'):","for x,y in('HO','HP','HS','UH'):")
sys.modules['mk140']=X.M;i=s.index("if 'U' in V: u,w=");exec(compile(s[:i],'read140.py','exec'))
if 'HO' in D: v=D['HO'];print('FROZEN:','HIGH START PAYS' if v[1]>0 else 'NOT' if v[2]<1.5 else 'OPEN',P(v))
