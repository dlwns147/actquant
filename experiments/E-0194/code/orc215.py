"""orc215.py: step 215 beside the frozen reading, written before any output (c163): (1) the frozen split inside N16 items only (47 of the maths items are N8). (2) CROSS-FITTED ORACLE: for each item state or KV is chosen by whichever ended sooner in one continuation, scored on the other (both ways, averaged; a tie takes the state); share ended by +8,192 against always-state, always-KV, and the better of the two a task. DEAD if oracle - best single below 3 points"""
import runpy,io,contextlib,json,numpy as np
with contextlib.redirect_stdout(io.StringIO()): G=runpy.run_path('read215.py')
R,K,T=G['R'],G['K'],G['T'];g=np.random.default_rng(2);M=8192;n=lambda a,k,s:min(R[a,k,s][1],M) if R[a,k,s][0] else M+1;e=lambda a,k,s:100.*(R[a,k,s][0]);o='12'
sp={x['rid'].split('_')[0]:x for x in json.load(open('/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/q179c50V_fR1.json'))['rows']};n16=set(i['group'] for i in json.load(open('/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/panel140/N16.json'))['items'])
def f(z): z=np.asarray(z,float);b=z[g.integers(0,len(z),(20000,len(z)))].mean(1);return f'{z.mean():+.1f} [{np.quantile(b,.025):.1f}, {np.quantile(b,.975):.1f}]'
for t in('maths','puzzles'):
    for nm,J in(('all',[k for k in K if T[k]==t]),('N16',[k for k in K if T[k]==t and k in n16]),('N8',[k for k in K if T[k]==t and k not in n16])):
        if J: print(t,nm,len(J),'ended: fS - fR',f([np.mean([e('fS',k,s)-e('fR',k,s) for s in o]) for k in J]),'| fK - fR',f([np.mean([e('fK',k,s)-e('fR',k,s) for s in o]) for k in J]),'| fS - fK',f([np.mean([e('fS',k,s)-e('fK',k,s) for s in o]) for k in J]))
for t in('maths','puzzles','both'):
    J=[k for k in K if t in('both',T[k])];C=[np.mean([e('fS' if n('fS',k,u)<=n('fK',k,u) else 'fK',k,v) for u,v in('12','21')]) for k in J];S=[np.mean([e('fS',k,s) for s in o]) for k in J];Q=[np.mean([e('fK',k,s) for s in o]) for k in J]
    print(t,f'oracle {np.mean(C):.1f} state {np.mean(S):.1f} KV {np.mean(Q):.1f} | oracle - state',f(np.subtract(C,S)),'| oracle - KV',f(np.subtract(C,Q)))
    print('   seed to seed, corr of (tokens state - KV):',round(float(np.corrcoef([n('fS',k,'1')-n('fK',k,'1') for k in J],[n('fS',k,'2')-n('fK',k,'2') for k in J])[0,1]),2))
