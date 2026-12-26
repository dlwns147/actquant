"""gradenat.py ARM:PARTS:N ... (container): natural answers only (user 12-26: no forced end). final194.grade as in score106.py's grade block, with e35 when the arm has one; nothing forced is read"""
import sys,os
from final194 import grade
A='/SSD/actquant_rloop/'
for s in sys.argv[1:]:
    a,k,n=s.split(':');e=f'e35_d13{a}';grade('d13'+a,[f'd13{a}_{i:02d}' for i in range(int(k))],[e] if os.path.exists(A+f'E-0191/specs/{e}.json') else [],True,int(n))
