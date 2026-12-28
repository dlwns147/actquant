"""mkplan214.py (container, CPU): E-0194/G79g4.pt, G79g5.pt, G79g6.pt = E-0189's DB7.pt with the widths of wid214.json (mk214.py), as mkplan212.py. Only widths differ from DB7. Names start with G79 because run179k.sh finds only such plans. A file on disk is compared, never replaced"""
import os
_f=os.path.join(os.path.dirname(os.path.abspath(__file__)),'mkplan212.py');_s=open(_f).read();_a="'/wid212.json'";assert _s.count(_a)==1,'mkplan212.py has changed'
exec(compile(_s.replace(_a,"'/wid214.json'"),_f,'exec'),globals())
