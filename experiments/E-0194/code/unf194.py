"""unf194.py: forced texts of step 1 (g_EX, g_LUa): why 'not finished'? answer tokens after the forced close, limit, box present, right by first box, repeats"""
import json,sys,re,numpy as np
X='/SSD/actquant_rloop/work/rloop/experiments'; sys.argv=['x','0']; q=open(X+'/E-0191/code/acc191.py').read(); exec(q[q.index('import json, os'):q.index("for a in ('EE'")])
Fd='../E-0191/out/f/'
for a in('EX','LUa'):
    S={x['rid']:x for x in json.load(open(f'../E-0191/specs/g_{a}.json'))['rows']};R=[json.loads(l) for l in open(Fd+f'g_{a}.jsonl')];o=[]
    print(a,'n_end - t_b',sorted({S[r['rid']]['n_end']-S[r['rid']]['t_b'] for r in R}),'len gen - t_b max',max(len(r['gen'])-S[r['rid']]['t_b'] for r in R))
    for r in R:
        g=r['gen'];i=r['meta']['item'];t=T.decode(g[g.index(248069)+1:],skip_special_tokens=False);m=i in G;tail=g[-300:];o.append((m,r['stopped'],len(g)-S[r['rid']]['t_b'],'\\boxed' in t,bool(m and right(t,G[i])),len(set(tail))/len(tail),S[r['rid']]['t_b']))
    o=np.array(o,float)
    for m in(1,0):
        for s in(1,0):
            z=o[(o[:,0]==m)&(o[:,1]==s)]
            if len(z): print('  has gold',m,'stopped',s,'n',len(z),'answer tokens quartiles',np.percentile(z[:,2],[0,25,50,75,100]).tolist(),'boxed',int(z[:,3].sum()),'right if graded as is',int(z[:,4].sum()),'distinct share of the last 300 tokens',np.median(z[:,5]).round(2),'t_b median',np.median(z[:,6]))
    for r in [r for r in R if not r['stopped'] and r['meta']['item'] in G][:4]: t=T.decode(r['gen'][r['gen'].index(248069)+1:]);print('  ##',G[r['meta']['item']],'|',t[:200].replace('\n',' / '),' ... ',t[-300:].replace('\n',' / '))
