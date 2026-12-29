"""grade270.py (host): step 270, the released LongProc countdown scores a text -> accuracy, partial accuracy; pairs by text, bootstrap 95 %. `test`: the reference scores 1, a cut reference and a planted wrong action score by place"""
import sys,os,json,io,contextlib;H=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,H);import numpy as np,mk270 as M
d,ev,tok,pick=M.load();B=M.D+'E-0194/b/'
CR=[]
ARM=dict(A='ref270_A',Z='q179t70Xz',Y='q179t70Xy',F='q179t70F',X='q179t70XE',S='q179t70XsE',N='q179t70NE')
def sc(t,i):
    x=d['data'][i]
    with contextlib.redirect_stdout(io.StringIO()):
        try: m=ev(t,dict(item=x))[0]
        except Exception: CR.append(i);m=ev(t.replace('<Solution>',''),dict(item=x))[0]  # the released scorer evals the solution text and dies on words in it: solution wrong, search scored as released
    return m['accuracy'],m['partial_accuracy']
if 'test' in sys.argv:
    r=d['data'][pick[0]]['reference_output'];L=r.split('\n');k=len(L)//2;bad=list(L);j=next(q for q in range(k,len(L)) if 'Pick two' in L[q]);bad[j]=bad[j].replace('(','(9',1);bad=[l for l in bad if '<Solution>' not in l]
    assert sc(r,pick[0])==(1,1);a=sc('\n'.join(L[:k]),pick[0]);b=sc('\n'.join(bad),pick[0]);print('whole 1; cut in half',a,'planted at half',b);assert a[0]==b[0]==0 and .4<b[1]<.65;sys.exit()
W=np.random.default_rng(0).multinomial(100,[.01]*100,4000)/100;Y={}
for a,f in ARM.items():
    f=B+f+'.jsonl'
    if not os.path.exists(f): continue
    o={}
    for l in open(f): r=json.loads(l);i=int(r['group'].split('_')[1]);o[i]=(*sc(tok.decode(r['gen']),i),bool(r.get('stopped')),len(r['gen']))
    if len(o)==100: Y[a]=np.array([o[i] for i in pick],float)
print('arm | accuracy % | partial accuracy % | ended by itself % | right among ended % | tokens')
for a,y in Y.items(): e=y[:,2]>0;print(f'{a} | {100*y[:,0].mean():.0f} | {100*y[:,1].mean():.1f} | {100*e.mean():.0f} | {100*y[e,0].mean() if e.any() else 0:.0f} | {y[:,3].mean():.0f}')
for a,b in('ZA','YZ','FZ','XN','XS','XZ','NZ'):
    if a in Y and b in Y: print(a,'-',b,' | '.join('%+.1f [%.1f, %.1f]'%(100*q.mean(),*(100*np.percentile(W@q,[2.5,97.5]))) for q in(Y[a][:,0]-Y[b][:,0],Y[a][:,1]-Y[b][:,1])))
print('texts whose solution the released scorer cannot read:',len(CR))
