"""read148.py [a|b] [1] [K|H] (host): arm JI (partner p75) beside JK, JS and the rival K: JK - JI = worth of the longer 8-bit state, JI - JS = worth of the KV history, 95 %, paired, items resampled as read144.py (its text is read at run time, not edited; hash pinned). No verdict: none is frozen here. 1 = seed 1 alone, else both seeds, each seed told too
Times told, from the ledger formulas text by text: the four of p75's table (JK's conversion of the state; JR's first 4-bit write after it; that write no longer fits; the limit) and JS's conversion = JI's. Before it JI, JS and JK are one run up to last digits"""
import os,sys,hashlib
F=os.path.join(os.path.dirname(os.path.abspath(__file__)),'read144.py');s=open(F).read();h=hashlib.md5(s.encode()).hexdigest();assert h=='7e6e8415b5202d288acdc088aad7006b',('read144.py has changed',h)
def rep(a,b,n=1):
    global s
    assert s.count(a)==n,(s.count(a),a);s=s.replace(a,b)
rep("import mk144 as X","import mk145 as X");rep("JK=f'd44{c}JK')","JK=f'd44{c}JK',JI=f'd48{c}JI')");rep("{RV,'JS'}<=set(V)","{'JK','JS','JI'}<=set(V)")
rep("(('JS',RV),('JK',RV),('JK','JS'))","(('JK','JI'),('JI','JS'),('JK','JS'),('JI',RV))",2)
rep("        if a=='JS': L0[k]=","        if a=='JK':\n            sc=X.sx(S);Q=X.simJ('HjR',p,p+x['n_end'],x['meta']['M']);w4=[n for n in Q if sc>0 and n>sc and Q[n][0][0]];JR1[k]=w4[0]-p if w4 else 1<<30;JR2[k]=next((n-p for n in Q if w4 and n>w4[0] and not Q[n][0][0]),1<<30);END[k]=x['n_end']\n        if a=='JS': L0[k]=")
rep("F={};L0={}","F={};L0={};JR1={};JR2={};END={}")
i=s.index("T=[(\"the rival's first lowering\"");j=s.index("for w,t in T:");s=s[:i]+"T=[('conversion of JS = of JI',{k:F['JS',k] for k in K}),('conversion of JK (p75)',{k:F['JK',k] for k in K}),(\"JR's first 4-bit write (p75)\",JR1),(\"JR's 4-bit writes cease to fit (p75)\",JR2),('the limit',END)]\n"+s[j:]
i=s.index("v=D['JS'+RV];print(");s=s[:i]+"""if len(SD)>1:
    SA=SD
    for q in SA: SD=q;print('seed',q,'alone:',*[f'{x} - {y} '+P(ci(lambda k:V[x][k][0]-V[y][k][0]))+' |' for x,y in(('JK','JI'),('JI','JS'))])
    SD=SA
print('READ: JK - JI = worth of the longer 8-bit state',P(D['JKJI']),'; JI - JS = worth of the KV history',P(D['JIJS']),OC)
"""
exec(compile(s,'read148(read144.py)','exec'),globals())
