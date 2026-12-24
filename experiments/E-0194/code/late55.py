"""quote54.py: which heads separate the four F maps (21 to 23 puzzles with a bare quotation mark inside the string) from HX1017 (3), by measured loss of old content, weak writes, noise (width)"""
import sys,numpy as np
R0='/SSD/actquant_rloop/work/rloop/experiments/E-0194/code/';s=open(R0+'mk55.py').read();exec(s[:s.index('def show')].replace("if sys.argv[1]=='go'","if 0"))
import re
S5=open(R0+'mk55.py').read();i=S5.index('wd=lambda');exec(S5[i:S5.index('\n',i)])
F=dict(HX='E-0183/plans/HX1017.pt',DB7='E-0189/plans/DB7.pt',F0='E-0194/F0.pt',C9='E-0194/C9.pt',D9='E-0194/D9.pt',F1='E-0194/F1.pt',F3='E-0194/F3.pt',F3m='E-0194/F3m.pt',F3p='E-0194/F3p.pt');J={k:wd(v) for k,v in F.items()};b=np.stack([np.load(C+f'U{w}_lin.npz')['b'].ravel() for w in BW],1).astype(float);r=np.arange(768)

f,h=J['F1'],J['HX'];d=L[r,f]-L[r,h]
for x,y in((11,16),(16,24)):
    q=(lay>=x)&(lay<y);print('layers',x,y-1,'F1 loses more than HX by .3:',int((q&(d>.3)).sum()),'HX more than F1:',int((q&(d<-.3)).sum()))
    for g in np.flatnonzero(q&(np.abs(d)>.3)&(mem>40)): print('  (%d,%d) mem %.0f loss F1 %.2f HX %.2f DB7 %.2f F0 %.2f C9 %.2f F3 %.2f F3p %.2f e %.2f dmg %.3f'%(g//32,g%32,mem[g],*[L[g,J[k][g]] for k in('F1','HX','DB7','F0','C9','F3','F3p')],e[g,f[g]],dm[g,f[g]]))
