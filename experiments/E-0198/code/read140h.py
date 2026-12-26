"""read140h.py [a|b|c] [1] (host; 1 = seed 1 alone): E-0194 step 140, arm H (4 > 3 > 2 bit) beside S O P (U). Written 12-27 before any output of H. Frozen rule of the lead's plan.md: HIGH START PAYS if H - O > 0 by its interval, NOT if its upper end < +1.5, else OPEN.
H (4 > 3 > 2) - O (3 > 2): the 4-bit phase, the prompt read at 4 bit and one more conversion. H - P: two whole methods (start 16 bit, unit, order, 3-bit step, 2-bit code all differ)"""
import sys,mk140h as X
s=open(X.L+'/'+('read140s.py' if '1' in sys.argv[2:] else 'read140.py')).read()
def sub(a,b):
    global s
    assert s.count(a)==1,a;s=s.replace(a,b)
sub("for a in 'SOPU':","for a in 'SOPUHRCK':");sub("for x,y in('OS','PS','OP','UO','UP','US'):","for x,y in('HO','HP','HS','UH','RH','RP','RO','CH','CS','KH','KS','KO','KP'):")
sys.modules['mk140']=X.M;i=s.index("if 'U' in V: u,w=");exec(compile(s[:i],'read140.py','exec'))
if 'HO' in D: v=D['HO'];print('FROZEN:','HIGH START PAYS' if v[1]>0 else 'NOT' if v[2]<1.5 else 'OPEN',P(v))
if 'RH' in D:
    v=D['RH'];print('FROZEN (plan.md step 2):','ORDER PAYS' if v[1]>0 else 'NOT' if v[2]<1.5 else 'OPEN',P(v));k=[i for i in K if max(V['H'][i][2],V['R'][i][2])>2535];print('texts where either arm passed 2,535 tokens',len(k),'right R',sum(V['R'][i][0] for i in k),'H',sum(V['H'][i][0] for i in k))
if 'CH' in D: v=D['CH'];print('FROZEN (plan.md step 3): C - H','NO ROOM' if v[2]<3 else 'ROOM' if v[1]>0 else 'OPEN',P(v))
