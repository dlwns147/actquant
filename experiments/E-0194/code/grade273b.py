"""grade273b.py (host): beside the frozen verdict of grade273.py (p132, written before any output of step 273), told as description only:
 1 by downgrade: lines 116-207 (some KV units still at 4 bit in every arm: 4 > 3 cuts) and lines 246-375 (no 4-bit unit left in any arm: 3 > 2 cuts), new recall errors arm - X
 2 coverage in the late window by distance: accesses an arm alone qualifies, its missing lines. A gain in 1 with clearly fewer qualified far accesses is NOT read as better recall: exchange stays open"""
import sys;sys.argv=['x'];from grade273 import *
print('\ncoverage: accesses qualified by the arm alone in its window, <= 32 lines back | over 32 | missing lines')
for a in Y:
    l,h=(214,405) if a.endswith('K') else (260,375);t=np.zeros_like(cl[a]);t[:,l:h]=1;print(f'  {a:4} lines {l+1}-{h}: {(cl[a]&t&(lag>0)&(lag<=32)).sum()} | {(cl[a]&t&(lag>32)).sum()} | {(Y[a][:,l:h,3]>0).sum()} of {100*(h-l)}')
for a in('Xa','Xd','Xe','XsH'):
    if a in Y: print(f'{a} - XH: 4 > 3 phase (lines 116-207) {pair(a,"XH",115,207,2.5)} | 3 > 2 phase (246-375) {pair(a,"XH",245,375,2.5)}')
