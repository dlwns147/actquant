"""post103.py (host, POST HOC): where step 103's PASS comes from. Parses read103.txt"""
import re,numpy as np,os
t=open(os.path.dirname(os.path.abspath(__file__))+'/../read103.txt').read();R=[];s=None
for l in t.split('\n'):
    m=re.match(r's = (\d+): mean KL',l)
    if m: s=int(m[1])
    m=re.match(r'\s+(\S+)\s+KV (\S+)\s+measured\s+([\d.]+)\s+\(.*?\)\s+G\s+([\d.]+)\s+I\s+([\d.]+)\s+S\s+([\d.]+)\s+freed state ([\d.]+) KV\s+([\d.]+)',l)
    if m: R.append((s,m[1],m[2],*map(float,m.groups()[2:])))
rk=lambda x:np.argsort(np.argsort(x));sp=lambda x,y:np.corrcoef(rk(x),rk(y))[0,1];n={'measured':3,'G':4,'I':5,'S':6}
G={'all 20':lambda r:True,'7 MB plans (7)':lambda r:r[1] in('HX1017','A2','DB7'),'without U3, U4 (14)':lambda r:r[1] not in('U3','U4'),'without 6 MB and all-2-bit (12)':lambda r:r[1] not in('S59b','G59b','U2')}
for g,f in G.items():
    print(g,{k:[round(float(sp([r[3] for r in R if r[0]==s and f(r)],[r[n[k]] for r in R if r[0]==s and f(r)])),2) for s in(2048,4096,6144)] for k in 'GIS'})
print('\nprice / measured (1 = calibrated)')
for p in('U2','G59b','S59b','U4','U3','DB7','HX1017','A2'):
    print('%-7s'%p,{k:[round(float(np.mean([r[n[k]]/r[3] for r in R if r[0]==s and r[1]==p])),2) for s in(2048,4096,6144)] for k in 'GIS'})
print('\nwhat narrowing KV adds on top of the state plan (x 1,000)')
for p in('HX1017','DB7','G59b','S59b'):
    for s in(2048,4096,6144):
        b=next(r for r in R if r[:3]==(s,p,'none'));print(p,s,*[(r[2],'measured +%.1f'%(r[3]-b[3]),'I +%.1f'%(r[5]-b[5]),'G +%.1f'%(r[4]-b[4])) for r in R if r[0]==s and r[1]==p and r[2]!='none'])
