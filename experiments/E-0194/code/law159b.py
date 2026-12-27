"""law159b.py (GPU; step 159 B, LAW CHECK of a middle width): law149.py (its text, not edited) with the extra loss of every write taken from the constants' own file (E191_CMP: array 'x'; none there = no loss, then = brn12_191.py). Everything else, measure and output, as law149.py; usage and env as there"""
import os
f=os.path.join(os.path.dirname(os.path.abspath(__file__)),'law149.py');s=open(f).read()
a="X=np.zeros((24,32),np.float32) if rs=='NONE' else np.load(os.path.join(os.path.dirname(CM.coef_path('A2')),'RES78.npz'))[rs].astype(np.float32)"
b="_z=np.load(CM.coef_path(os.environ['E191_CMP']));assert (rs=='NONE')==('x' not in _z.files),(rs,_z.files);X=np.zeros((24,32),np.float32) if rs=='NONE' else _z['x'].astype(np.float32)"
assert s.count(a)==1,'law149.py has changed';exec(compile(s.replace(a,b),f,'exec'),globals())
