"""mk140c2.py end2 | grade2 ARM (cK ..): N16 seed 2 = parts 08 to 15 -> e35_d40ARM2, pu_d40ARM2_*. The lead's end140s.py / grade140s.py with the part list and the seed digit changed; mk140h.py stays as it is (pinned by step 147)"""
import sys,os
import mk140h as X
w,a=sys.argv[1:3];assert a[0]=='c';f=dict(end2='end140s.py',grade2='grade140s.py')[w];s=open(os.path.join(X.L,f)).read();q=dict(end2="{a}1.json",grade2="N='d40'+a+'1'")[w];g='_0[0-3].json';assert s.count(g)==1 and s.count(q)==1
i=s.index("sorted(glob.glob(R+f'bd40{a}_0[0-3].json'))" if w=='grade2' else "sorted(glob.glob(M.R+f'bd40{a}_0[0-3].json'))");s=s.replace("sorted(glob.glob(%sf'bd40{a}_0[0-3].json'))"%('R+' if w=='grade2' else 'M.R+'),"[%sf'bd40{a}_{k:02d}.json' for k in range(8,16)]"%('R+' if w=='grade2' else 'M.R+')).replace(q,q.replace('1','2'))
sys.argv=[f,a];sys.modules['mk140']=X.M;exec(compile(s,f,'exec'),dict(__name__='__main__',__file__=os.path.join(X.L,f)))
