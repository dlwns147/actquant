"""inject130.py (step 130): inject121d.py with other rows: whole plans' full-size errors injected into the exact run on calibration windows; window = HOR whole. usage as inject121d.py"""
import os
s=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'inject121d.py')).read()
def r(a,b):
    global s
    assert s.count(a)==1,a;s=s.replace(a,b)
i=s.index("    B=dict(I7=") if "\n    B=dict(I7=" in s else -1;assert i>0;j=s.index("    W=np.array(P.W);f=lambda i")
s=s[:i]+"""    PL=dict(HX='E-0183/plans/HX1017.pt',DB7='E-0189/plans/DB7.pt',**{k:f'E-0194/{k}.pt' for k in('A2','E32','W32','W16b','P32','V32','I7','G7','V7','O7','C7')});B={k:b(v) for k,v in PL.items()};R=[('zero','I7','all',0,0,0,0)]+[(k,k,'all',1.,1.,0,0) for k in PL]+[('I7_55','I7','55',1.,1.,0,0),('I7_57','I7','57',1.,1.,0,0),('zero2','HX','all',0,0,0,0)]
"""+s[j:]
r("P.HOR=min(HM,-(-(len(t['prompt_ids'])+t['meta']['end']-P.SS[0])//128)*128)","P.HOR=HM")
exec(compile(s,'inject130','exec'))
