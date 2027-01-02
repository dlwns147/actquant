"""read429.py (host; step 429): frozen reading, written 2027-01-02 before any output of the step
Items resampled, an item's four draws together, 20,000 times; contrasts W1 - E, R1 - E, W9 - E, and directly R1 - W1, W9 - R1, W9 - W1: 98.33 % each
MAIN      length: log of (mean tokens to the end, a text that runs on counts 12,288) arm against arm, as a ratio. LEVEL = the whole interval inside 0.95 to 1.05 (looked at first); LONGER / SHORTER = the point beyond 5 % and the interval off 1; else UNCLEAR (amended 01-02 09:4x on p212, before any output: an interval such as 1.01 to 1.04 was called LONGER)
SECOND    share ended by the method's .50 wall (wall407_u50.json + 128) and by its first cut; right by 12,288; right by the wall; right among texts both ended (selected texts: told beside only). Level here = interval inside +-3 points: four draws cannot show it (c188: half-width 4.0 to 4.7), so no branch rests on it
BRANCHES  W1 SHORTER, W9 LEVEL: every-write coding shortens texts, the refusal of once in 9 rested on that defect -> once in 9 (published) becomes the one write rule for a new check under falling widths
          W9 LONGER, W1 LEVEL: the delayed fold lengthens; R1 level -> a width conversion for R1 is worth building; R1 longer too -> the waiting writes carry it
          both SHORTER / both LONGER: coding itself moves length; the smaller |log ratio| is told, no rule adopted by length
          both LEVEL: the rules do not differ in length before cuts; the falling-width gap (Oi) then comes with the cuts, or was draws
          else UNCLEAR: one extension, four more draws of every arm, only if W9 - W1 is itself LONGER / SHORTER or a main contrast's point is beyond 5 %; after it no more
FALLING   .50, once in 9 - every write on the NEW seeds alone (Oi - Ov), then four draws (Of, Oi - Og, Ov): right and ended; the -7.25 REPEATS if the new draws alone are <= -3 with the 95 % interval below 0; was DRAWS if their lower end is above -3; INTERACTION = that gap in ended by the wall less the same gap with nothing lowered: PROVISIONAL, 60 slots and carriers against 100 slots, unless the saved tokens of a write rule agree before the first cut (owed, CPU job). If the -7.25 repeats, W9 is adopted only after falling widths and KOR, even if LEVEL here (p212)
No outcome credits allocation or is told as a gain by earlier endings (user 12-29)"""
import json,os,numpy as np
B='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/side_q179u50';R=lambda a:json.load(open(B+a+'.json'))['rows'];g=np.random.default_rng(0);HERE=os.path.dirname(os.path.abspath(__file__))
W={int(k):v+128 for k,v in json.load(open(HERE+'/wall407_u50.json')).items()};C={len(y['prompt_ids']):y['meta']['tab'][0][0]-len(y['prompt_ids']) for y in json.load(open('/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/q179u50Og0.json'))['rows']};A=dict(E=('Ye','Yf'),W1=('Yw','Yx'),R1=('Yr','Ys'),W9=('Yn','Yo'));J=sorted({i[:-2] for i in R('Og')});assert len(J)==200;I=g.integers(200,size=(20000,200));X={}
def load(ps):
    o=[]
    for p in ps:
        r=R(p);assert len(r)==400;o+=[[r[j+s] for j in J] for s in('#1','#2')]
    f=lambda k:np.array([[float(k(q)) for q in d] for d in o]).T
    return dict(n=f(lambda q:min(q['n'],12288) if q['stopped'] else 12288),end=100*f(lambda q:q['stopped']),right=100*f(lambda q:q['right']),wall=100*f(lambda q:q['stopped'] and q['n']<=W[q['p']]),cut=100*f(lambda q:q['stopped'] and q['n']<=C[q['p']]),rwall=100*f(lambda q:q['right'] and q['n']<=W[q['p']]),s=f(lambda q:q['stopped']),r=f(lambda q:q['right']))
T=np.array([R('Og')[j+'#1']['task'] for j in J]);q=lambda b,p:np.percentile(b,(p,100-p));P=.8335;pm=lambda d,p=P:'%+.2f [%.2f, %.2f]'%(d.mean(),*q(d[I].mean(1),p))
if __name__=='__main__':
    X={k:load(v) for k,v in A.items()};V={}
    for k,x in X.items(): print(k,'mean tokens %.0f | ended %.1f, by the wall %.1f | right %.1f, by the wall %.1f'%tuple(x[m].mean() for m in('n','end','wall','right','rwall')),'| maths / puzzles right %.1f / %.1f'%tuple(x['right'][T==t].mean() for t in('math','zebra')))
    for a,b in(('W1','E'),('R1','E'),('W9','E'),('R1','W1'),('W9','R1'),('W9','W1')):
        x,y=X[a],X[b];u,v=x['n'].mean(1),y['n'].mean(1);lo,hi=q(u[I].mean(1)/v[I].mean(1),P);V[a,b]='LEVEL' if lo>=.95 and hi<=1.05 else 'LONGER' if lo>1 and u.mean()/v.mean()>1.05 else 'SHORTER' if hi<1 and u.mean()/v.mean()<.95 else 'UNCLEAR'
        c=x['s']*y['s'];bo=100*((x['r']-y['r'])*c).sum(1);n=c.sum(1);z=bo[I].sum(1)/n[I].sum(1)
        print(a,'-',b,'| length x %.3f [%.3f, %.3f]'%(u.mean()/v.mean(),lo,hi),V[a,b],'(maths %.3f, puzzles %.3f)'%tuple(u[T==t].mean()/v[T==t].mean() for t in('math','zebra')),'|',*(f"{t} {pm(x[m].mean(1)-y[m].mean(1))} |" for t,m in(('ended','end'),('ended by the wall','wall'),('ended by the first cut','cut'),('right','right'),('right by the wall','rwall'))),'right, both ended %+.2f [%.2f, %.2f]'%(bo.sum()/n.sum(),*q(z,P)))
    print('VERDICT W1 %s, R1 %s, W9 %s against the exact state; W9 against W1 %s'%(V['W1','E'],V['R1','E'],V['W9','E'],V['W9','W1']))
    print('SENSITIVITY (p213), the second draw of the first seeds left out of every arm (u50Ye1 missed the recurrence bar by 2 %):')
    for a,b in(('W1','E'),('R1','E'),('W9','E'),('R1','W1'),('W9','R1'),('W9','W1')):
        u,v=(np.delete(X[k]['n'],1,1).mean(1) for k in(a,b));t=u[I].mean(1)/v[I].mean(1);m=u.mean()/v.mean();lo,hi=q(t,P);print('  ',a,'-',b,'x %.3f [%.3f, %.3f]'%(m,lo,hi),'LEVEL' if lo>=.95 and hi<=1.05 else 'LONGER' if lo>1 and m>1.05 else 'SHORTER' if hi<1 and m<.95 else 'UNCLEAR')
    N,O=load(('Oi',)),load(('Ov',));a=N['right'].mean(1)-O['right'].mean(1);lo,hi=q(a[I].mean(1),2.5);print('FALLING .50, new seeds: right',pm(a,2.5),'REPEATS' if a.mean()<=-3 and hi<0 else 'DRAWS' if lo>-3 else 'OPEN','| ended',pm(N['end'].mean(1)-O['end'].mean(1),2.5))
    F,G=load(('Of','Oi')),load(('Og','Ov'));e=F['end'].mean(1)-G['end'].mean(1);w=X['W9']['wall'].mean(1)-X['W1']['wall'].mean(1);print('four draws: right',pm(F['right'].mean(1)-G['right'].mean(1),2.5),'| ended',pm(e,2.5),'| INTERACTION with falling widths',pm(e-w,2.5))
