import sys;sys.path.insert(0,'.')
import numpy as np,sched179 as S
x,s_=S.load(S.O+'p179h_k1');st,kv=S.prices(x,np.arange(32));m=S.menu('cells_all.npz',[])
p=200
# same cap in bytes, three target lengths: is the list of cuts a prefix?
for k in('N4','N8','N16'):
    M=S.cap(.5,k,p);E={T:S.solve('Q',M,p,T,st,kv,m,0) for T in(5120,12288,24576)}
    a=E[24576][0]
    for T in(5120,12288): print(k,'cap',M,'T',T,'events',len(E[T][0]),'prefix of the longest:',E[T][0]==a[:len(E[T][0])])
    w=S.walk if 0 else None
for k,T in(('N4',5120),('N8',12288),('N16',24576)):
    st8=S.UB;b=(p+T)//128
    print(k,'state 8 bit / nothing lowered %.3f'%(st8/(st8+S.WIN+b*S.B4)),' | at the end, all 2 bit: %.3f'%((96+768*S.K9.c(2))/((96+768*S.K9.c(2))+S.WIN+b*S.B2)))
