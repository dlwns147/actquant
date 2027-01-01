"""read423h.py (step 423, p208; written 01-02 04:0x before it was read; no verdict): D on counter pairs where ONLY order or head choice differs and the answers do not: Od - On (our KV order and depth at the rival's two times, answers -0.16 [-1.36, 1.01]), Og - Op (GGA+PW's head order against ours, 45.6 / 45.4). A confident D there = it cannot be used as the price of a unit."""
import read423c as R
R.show('cnt Od - On',('kr1',),'Od','On',-.16,(None,));R.show('cnt Og - Op',('kr1',),'Og','Op',.2,(None,))
