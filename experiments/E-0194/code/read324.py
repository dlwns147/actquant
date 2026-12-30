"""read324.py KEY (host): step 324, rules of plan.md line 1 (frozen 12-31 08:17), written before any output. KL sums over the text -> a token; measured = whole-state codec rows of set A (hy322a_KEY, once in 9)"""
import json,sys,glob,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';K=sys.argv[1];SW=[8,6,4,3,2];M={}
for i in range(4):
    z=np.load(D+f'E-0194/b/hy322a_{K}_{i}.jsonl.kl.npz');s=json.load(open(D+f'E-0191/specs/hy322a_{K}_{i}.json'))
    for r,k in zip(s['rows'],z['kl']): M[r['rid']]=np.array([k[j].mean() for b in SW for j,a in enumerate(s['arms']) if a==[b,9]],float)
f=lambda v:' '.join('%.3g'%y for y in v);ok=[];sat=[];inter=[];lin=[];lev=[];T=3072
for p in sorted(glob.glob(D+f'E-0194/b/pi324_{K}_*.jsonl.pi.npz')):
    z=np.load(p)
    for i,t in enumerate(z['rids']):
        t=str(t);F=json.loads(str(z[f'F_{i}']));m=M[t];P=z[f'pi_{i}'];a=np.array([F[f'all|{b}|1'] for b in SW])/T;g=np.array([F[f'sign|{b}|1'] for b in SW])/T;q=P.sum((0,1));one=F['one|4|1']/(100*F['one|4|0.1']);it=F['all|4|1']/(F['one|4|1']+F['rest|4|1'])
        ok.append(.5<=a[2]/m[2]<=2);sat.append(one);inter.append(it);lin.append(F['lin|4']/F['all|4|1']);lev.append(m[1:4]/q[1:4])
        print(t,'\n  8 6 4 3 2 bit: measured',f(m),'| injected',f(a),'| injected with signs',f(g),'| path price',f(q),'| measured / price',f(m/q));print('  4 bit D(a): one',f([F[f'one|4|{x}'] for x in('0.01','0.03','0.1','0.3','1')]),'| rest',f([F[f'rest|4|{x}'] for x in('0.01','0.03','0.1','0.3','1')]),'| all',f([F[f'all|4|{x}'] for x in('0.003','0.01','0.03','0.1','0.3','1')]),'floor %.2g'%F['floor'],'| one: D(1) / 100 D(.1) %.3f | all / (one + rest) %.3f | softmax KL of the linear shift / D(1) %.3g (from .01 %.3g)'%(one,it,lin[-1],F['lin|4|.01']/F['all|4|1']))
n=len(ok);lev=np.array(lev);print('\nFROZEN, texts',n);print('injection stands for the store:',sum(ok),'of',n,'(6 asked)');print('one head bends (< .5):',sum(x<.5 for x in sat),'| heads interact (one >= .5, all / parts < .5):',sum(x>=.5 and y<.5 for x,y in zip(sat,inter)));print('linear shift, softmax KL in [.5, 2]:',sum(.5<=x<=2 for x in lin));w=((lev>=.5)&(lev<=2)).all(1);print('path price measured / forecast in [.5, 2] at 6, 4, 3 bit:',int(w.sum()),'(6 asked)','PASS' if w.sum()>=6 else 'FAIL')
