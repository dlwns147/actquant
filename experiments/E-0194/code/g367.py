"""g367.py = g368.py with step 367's arm B (2611.38968, its own state code + PW; byte check mk179.py) = g361.py (container, CPU; same arguments) with step 368's arms T F E W (PM-KVQ as published: N A H I with a final width a layer) and ledger368.py as their byte check"""
import sys,os
_f=os.path.join(os.path.dirname(os.path.abspath(__file__)),'g361.py');_s=open(_f).read();_a="exec(compile(s.replace(a,";assert _s.count(_a)==1
_s=_s.replace(_a,r"""b="\nparts=lambda r,c,a:";c="('/ledger214.py' if spec(n)['driver']=='joint214' else '/mk179.py')";assert s.count(b)==1==s.count(c);s=s.replace(b,"\nNAME.update(T='PM-KVQ + program, 8 bit',F='PM-KVQ + program @4',E='PM-KVQ + program @5',W='PM-KVQ + program @6',B='2611.38968 own code + PW')"+b).replace(c,"('/ledger368.py' if spec(n)['driver'] in('joint184','joint214') else '/mk179.py')")
"""+_a);exec(compile(_s,_f,'exec'),globals())
