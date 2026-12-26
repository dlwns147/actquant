"""cpu145.py: CPU test of joint145.py on specs/s145.json = cpu144.py's (stubs: model, prefill, layer step, attention kernel, br185's loop; ph not covered)"""
import os
def go(Mo):
    s=open(os.path.join(Mo.D0,'cpu144.py')).read()
    for a,b in(("mk144 as MK\n","mk145 as MK\n"),("in('HjS','HjK')","in('HjS','HjK','HjR')"),("import mk144 as MK,","import mk145 as MK,"),(";ns=dict(",".replace('W.converted==3','W.converted==5');ns=dict(")): assert s.count(a)==1,(a,s.count(a));s=s.replace(a,b)
    n=dict(__name__='cpu144');exec(compile(s,'cpu144.py','exec'),n);n['go'](Mo)
