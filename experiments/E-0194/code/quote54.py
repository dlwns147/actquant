"""quote54.py: which heads separate the four F maps (21 to 23 puzzles with a bare quotation mark inside the string) from HX1017 (3), by measured loss of old content, weak writes, noise (width)"""
import sys,numpy as np
R0='/SSD/actquant_rloop/work/rloop/experiments/E-0194/code/';s=open(R0+'mk55.py').read();exec(s[:s.index('def show')].replace("if sys.argv[1]=='go'","if 0"))
import re
S5=open(R0+'mk55.py').read();i=S5.index('wd=lambda');exec(S5[i:S5.index('\n',i)])
F=dict(HX='E-0183/plans/HX1017.pt',DB7='E-0189/plans/DB7.pt',F0='E-0194/F0.pt',C9='E-0194/C9.pt',D9='E-0194/D9.pt',F1='E-0194/F1.pt',F3='E-0194/F3.pt',F3m='E-0194/F3m.pt',F3p='E-0194/F3p.pt');J={k:wd(v) for k,v in F.items()};b=np.stack([np.load(C+f'U{w}_lin.npz')['b'].ravel() for w in BW],1).astype(float);r=np.arange(768)
print('sum over heads of loss, memory class x band; columns',list(J))
for nm,z in(('mem<=5',mem<=5),('5-15',(mem>5)&(mem<=15)),('15-40',(mem>15)&(mem<=40)),('40-200',(mem>40)&(mem<=200)),('>200',mem>200)):
    for x,y in((0,1),(1,6),(6,11),(11,16),(16,24)):
        q=z&(lay>=x)&(lay<y);print(f'  {nm:7} layers {x}-{y-1} heads {q.sum():3}','loss',[round(float(L[r,j][q].sum()),1) for j in J.values()],'weak b',[round(float(b[r,j][q].sum()),1) for j in J.values()],'2-bit',[int((bw[j][q]==2).sum()) for j in J.values()])
A=np.stack([L[r,J[k]] for k in('F1','F3','F3m','F3p')]).min(0);Bm=np.stack([L[r,J[k]] for k in('HX',)]).max(0);d=(A-Bm)*(mem>5);print('heads where every F map loses more than HX1017:')
for h in np.argsort(-d)[:30]: print('  layer %d head %d memory %.0f loss F min %.2f HX %.2f DB7 %.2f F0 %.2f C9 %.2f; widths HX %d F1 %d F3 %d DB7 %d F0 %d C9 %d; e %.2f damage %.4f'%(h//32,h%32,mem[h],A[h],L[h,J['HX'][h]],L[h,J['DB7'][h]],L[h,J['F0'][h]],L[h,J['C9'][h]],*[bw[J[k][h]] for k in('HX','F1','F3','DB7','F0','C9')],e[h,J['F1'][h]],dm[h,J['F1'][h]]))
