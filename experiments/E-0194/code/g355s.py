"""g355s.py end|grade (container, CPU): read179a.py's end rule and grading, unchanged, on step 355's static rows q179r60G0, 1 (class letter r = N4, target 5,120)"""
import sys,os
f=os.path.join(os.path.dirname(os.path.abspath(__file__)),'read179a.py');s=open(f).read();a="CL=dict(a=('N4',5120,50),";assert s.count(a)==1;__file__=f;sys.argv=[f,sys.argv[1],'60','r','G'];exec(compile(s.replace(a,a+"r=('N4',5120,50),"),f,'exec'))
