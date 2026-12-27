"""speed150.py fit | pred CLASS ARM [s] (host, counting only): one-factor time model of the joint gain (review 1227-0945 D2, frozen before F4, N16 and JI were graded).
A text of the rival K that ends at n written tokens ends in the joint arm at s*n while the state is 8 bit with the held law (the first c written tokens, c from the ledger formula), and one token a token after: s*n if s*n <= c, else n - c*(1/s - 1). Right or wrong stays as in K.
A K text still running at the limit L: the model reaches K's token T = L + c*(1/s - 1); it ends in between with hazard h (ends in L*3/4..L over text tokens lived there, by task), right with K's share among the ends there. s = the least square of right-by-t curves on N8 JK, t = L/12..L.
Reads the rival's results only, except in fit"""
import json,sys,os,math,glob
import mk144 as X, mk148 as Y
E=X.E;R=X.R;CL=dict(a=('d40aK','d44a','N4',5120),b=('d40bK','d44b','N8',12288),c=('d40cK1','d44c','N16',24576),f=('d47aK','d47a','F4',5120))
def res(n): return {y['id']:(y['value']>0 and not y['hit_cap'],not y['hit_cap'],y['n_gen'],t) for t in('math','zebra') for y in map(json.loads,open(E+f'results/pu_{n}_{t}.jsonl'))}
def conv(c,a,V):
    k={'JS':'HjS','JK':'HjK','JI':'HjS'}[a];o={}
    for f in glob.glob(R+f"b{CL[c][1]}JK_[0-9][0-9].json"):
        for x in json.load(open(f))['rows']:
            i=x['group']+'#'+x['rid'][-1]
            if i in V: p=len(x['prompt_ids']);S=X.s0(k,p,p+x['n_end'],x['meta']['M']) if hasattr(X,'s0') else Y.s0(k,p,p+x['n_end'],x['meta']['M']);z=X.sx(S);o[i]=z-p if z>0 else x['n_end']
    assert set(o)==set(V),(len(o),len(V));return o
def haz(V,L):
    H={}
    for t in('math','zebra'):
        u=[v for v in V.values() if v[3]==t];e=[v for v in u if v[1] and v[2]>.75*L];T=sum(max(0,min(v[2],L)-.75*L) for v in u);H[t]=(len(e)/max(1,T),sum(v[0] for v in e)/max(1,len(e)))
    return H
def model(V,C,s,L,ts):
    H=haz(V,L);o=[0.]*len(ts)
    for i,v in V.items():
        c=C[i];g=c*(1/s-1);inv=lambda t:t/s if t<=c else t+g
        for q,t in enumerate(ts):
            T=inv(t)
            if v[1]: o[q]+=v[0]*(v[2]<=T)
            elif T>L: h,r=H[v[3]];o[q]+=r*(1-math.exp(-h*(T-L)))
    return [100*x/len(V) for x in o]
cur=lambda V,ts:[100*sum(v[0] and v[2]<=t for v in V.values())/len(V) for t in ts]
def fit():
    V=res('d40bK');W=res('d44bJK');L=12288;ts=[L*k//12 for k in range(1,13)];C=conv('b','JK',V);y=cur(W,ts);b=min((sum((a-z)**2 for a,z in zip(model(V,C,s/200,L,ts),y)),s/200) for s in range(120,201));print('s fitted on N8 JK:',b[1],'rms',round((b[0]/12)**.5,2));s=b[1]
    print('  t     ',ts);print('  K     ',[round(x,1) for x in cur(V,ts)]);print('  JK    ',[round(x,1) for x in y]);print('  model ',[round(x,1) for x in model(V,C,s,L,ts)])
    for c,a in(('b','JS'),('a','JK'),('a','JS')):
        L=CL[c][3];V=res(CL[c][0]);w=res(CL[c][1]+a);m=model(V,conv(c,a,V),s,L,[L])[0];k=cur(V,[L])[0];print(f'  not fitted: {CL[c][2]} {a} - K model {m-k:+.1f} measured {cur(w,[L])[0]-k:+.1f}')
    return s
def pred(c,a,s):
    L=CL[c][3];V=res(CL[c][0]);C=conv(c,a,V);f=lambda t:100*sum(v[0] for v in V.values() if t in(None,v[3]))/max(1,sum(t in(None,v[3]) for v in V.values()))
    print(f'{CL[c][2]} {a}: K {f(None):.1f} | model {a} - K',f'{model(V,C,s,L,[L])[0]-f(None):+.1f}','| never lowered (C = L)',f'{model(V,{i:L for i in V},s,L,[L])[0]-f(None):+.1f}')
if __name__!="__main__": pass
elif sys.argv[1]=="fit": fit()
else: pred(sys.argv[2],sys.argv[3],float(sys.argv[4]))
