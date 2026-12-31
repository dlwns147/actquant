"""g361.py = read179a.py's arguments (container, CPU): its end rule, grading and reading, unchanged, on step 361's main table: class r = N4, u = N8, v = N16 (prompt run exact)"""
import sys,os
f=os.path.join(os.path.dirname(os.path.abspath(__file__)),'read179a.py');s=open(f).read();a="CL=dict(a=('N4',5120,50),";assert s.count(a)==1;__file__=f;sys.argv=[f]+sys.argv[1:];exec(compile(s.replace(a,a+"r=('N4',5120,50),u=('N8',12288,50),v=('N16',24576,25),"),f,'exec'))
