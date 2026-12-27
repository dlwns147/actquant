"""mk179kq.py = mk179k.py (read at run time) for arm w too: rows 0 and 1 of its smoke get one table, as the other arms"""
import os
_f=os.path.join(os.path.dirname(os.path.abspath(__file__)),'mk179k.py');_s=open(_f).read();_a="a in 'jsuf'";assert _s.count(_a)==1;exec(compile(_s.replace(_a,"a in 'jsufw'"),_f,'exec'),globals())
