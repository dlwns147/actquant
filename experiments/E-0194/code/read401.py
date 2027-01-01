"""read401.py kr1|main (host; step 401): the frozen reading of mk401.py and of reach401.json, written before any output of O4 O5 O6 O8. main: 8K (Og = mean of Og and Ov; mean 5 = Oc) and 4K, whole right rate, an item's rows resampled together, 95 % and simultaneous 98.75 %. kr1: counters as read399d.py, all arms cut at Og's last token, 'inside' = both cut at the fixed arm's own reach"""
import json,sys,numpy as np
g=np.random.default_rng(0);f=lambda d,q,b:'%+.2f [%.2f, %.2f]'%(d,*np.percentile(b,(q,100-q)))
if sys.argv[1]=='kr1':
    import tokenizers,mk318c as S,grade269 as G,mk179 as K9,verify179 as V
    T=tokenizers.Tokenizer.from_file(G.D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');NI=100;I=[S.gen(i) for i in range(NI)];W=g.multinomial(NI,[1/NI]*NI,20000);Y,X,re={},{},{}
    A=['Og','O4','Oa','O6','O8','H','A']
    for a in A:
        y=json.load(open(f'{K9.SP}/q179kr1{a}.json'))['rows'][0];p,L=len(y['prompt_ids']),y['n_end'];o={int(r['rid'].split('_')[1]):r['gen'] for r in map(json.loads,open(G.D+f'E-0194/b/q179kr1{a}.jsonl'))};assert len(o)==NI,a;X[a]=o;re[a]=min(L,max(map(len,o.values())))
    gr=lambda a,N:np.stack([G.one(*I[i],T.decode(X[a][i][:N])) for i in range(NI)]);N=re['Og'];m=lambda y:100*(y[:,:,4]>0).mean(1);ci=lambda d,q=.625:f(d.mean(),q,W@d/NI)
    for a in A: Y[a]=gr(a,N);r=Y[a][:,:,4]>0;print(a,'right %.1f'%(100*r.mean()),'by quarter',(100*r.reshape(NI,4,180).mean((0,2))).round(1).tolist(),'written %.1f'%(100*(Y[a][:,:,3]==0).mean()),'last token',re[a])
    for a in A[1:5]:
        k=(Y['Og'][:,:,3]==0)&(Y[a][:,:,3]==0);d=np.array([100*((Y['Og'][i,k[i],4]>0).mean()-(Y[a][i,k[i],4]>0).mean()) if k[i].any() else 0. for i in range(NI)]);print('Og -',a,ci(m(Y['Og'])-m(Y[a])),'| both wrote',ci(d),'| inside',re[a],ci(m(gr('Og',re[a]))-m(gr(a,re[a]))))
    for a,b in(('O4','A'),('Oa','H')): print(a,'-',b,'(on demand against two lots, same state)',ci(m(Y[a])-m(Y[b]),2.5))
    sys.exit()
B='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/';R=lambda c,a:json.load(open(B+f'side_q179{c}50{a}.json'))['rows'];P=json.load(open('reach401.json'));D={}
def item(c,A,k='right'):
    o={};t={}
    for a in A:
        r=R(c,a);assert len(r)==400,(c,a)
        for i,x in r.items(): j=i.split('#')[0];o.setdefault(j,[]).append(100*x[k]);t[j]=x['task']
    return {j:np.mean(v) for j,v in o.items()},t
ar=lambda c,a:['Og','Ov'] if (c,a)==('u','Og') else ['Oc'] if (c,a)==('u','O5') else [a]
def est(cells,a,k='right'):
    X=[]
    for c in cells:
        p,t=item(c,ar(c,'Og'),k);q,_=item(c,ar(c,a),k);assert set(p)==set(q);X+=[np.array([p[j]-q[j] for j in sorted(p) if t[j]==s]) for s in('math','zebra')]
    n=sum(map(len,X));return sum(x.sum() for x in X)/n,[sum(x[g.integers(len(x),size=len(x))].sum() for x in X)/n for _ in range(10000)]
F=('O4','O5','O6','O8')
for c,n in(('u','8K'),('r','4K')):
    print(n,{a:(round(float(np.mean(list(item(c,ar(c,a))[0].values()))),1),'ended %.1f'%np.mean(list(item(c,ar(c,a),'stopped')[0].values()))) for a in('Og',)+F})
    for a in F:
        d,b=est(c,a);z=P[c+'50'+('Oc' if (c,a)==('u','O5') else a)];l,h=np.percentile(b,(2.5,97.5));print(' ',n,'Og -',a,f(d,2.5,b),'| by reach alone %+.1f [%.1f, %.1f]: %s'%(*z,'HOLDS' if l<=z[0]<=h else 'above: more than reach' if l>z[0] else 'below'))
v={a:est('ur',a) for a in F}
for a in F: print('POOLED Og -',a,f(v[a][0],.625,v[a][1]))
b=min(F,key=lambda a:v[a][0]);l,h=np.percentile(v[b][1],(.625,99.375));print('best fixed width pooled:',b,'| VERDICT','THE FALL IS NEEDED' if v[b][0]>=3 and l>0 else 'NOT NEEDED' if any(np.percentile(v[a][1],99.375)<3 for a in F) else 'OPEN')
