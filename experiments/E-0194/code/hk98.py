"""d22_8k.py (host): p44: on record, the forgetting of HX1017's 22 heads (all of step 92's 16 among them) put into the REAL codec of DB7 (step 28), read at 8,192 tokens with the broken answers apart; and p44's overlap of D0r's broken answers with deployed DB7 on the fresh puzzles"""
import sys,os,io,contextlib,json,numpy as np
h0=os.path.dirname(os.path.abspath(__file__));__file__=h0+'/len91.py';sys.argv=['x']
with contextlib.redirect_stdout(io.StringIO()): exec(open(h0+'/len91.py').read().replace("replace('__file__',repr(h+'/len90.py'))","replace('__file__',repr(h+'/len90.py'),1)") if 0 else open(h0+'/len91.py').read())
P['HK']=nat('HK');N_=('DBR','HK','RSR','K56','H0r','EE')
for n in('K56',): P[n]=nat(n)
for nm,I in(('all',I0),('puzzles',[k for k in I0 if k[0]=='zebra']),('maths',[k for k in I0 if k[0]=='math'])):
    v={n:np.array([one(n,k,8192,False) for k in I]) for n in N_};fi={n:np.array([P[n][k][1]<=8192 and not P[n][k][2] for k in I]) for n in N_}
    print(nm,' | '.join('%s right %.1f finished %.1f wrong of finished %.1f %%'%(n,v[n].mean(),100*fi[n].mean(),100-v[n][fi[n]].mean()) for n in N_));print('  ',' | '.join('%s - %s %s'%(x,y,q(c(v[x]-v[y]))) for x,y in(('HK','RSR'),('RSR','DBR'),('K56','H0r'))))
a,b_=('HK','RSR');J=[k for k in I0 if all(P[n][k][1]<=8192 and not P[n][k][2] for n in(a,b_))]
for nm,I in(('finished in both',J),('finished in both, puzzles',[k for k in J if k[0]=='zebra'])):
    d=np.array([one(a,k,8192,False)-one(b_,k,8192,False) for k in I]);print(nm,len(I),'HK - RSR right',q(c(d)))
print('median tokens',{n:int(np.median([P[n][k][1] for k in I0])) for n in N_})
