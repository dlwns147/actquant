"""read300h.py: step 300 b (r3893 to r3900) with the clean window; the reference is X's own 8-bit start (old write rule), so F / X is a distance to that, NOT to the exact state: told only"""
import pairsx as P
M,rc=P.load('q179c50V_fG','../info300g.json','_300g');P.show(M,rc,(('F','X'),('G','X'),('G','F')),'X')
import numpy as np
for c in('N4','N8'): print(c,'KL a token before X\'s first cut, m nats:',{a:round(1e3*np.mean([M[f'{a}{c}_50'][g][0][:M[f"X{c}_50"][g][1]].mean() for g in rc]),2) for a in 'XFG'})
