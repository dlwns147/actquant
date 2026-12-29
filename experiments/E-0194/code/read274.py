"""read274.py A|B (host): step 274 by the frozen rule of mk274.py. A = single units -> ../sel274.json"""
import sys,os,json,glob,numpy as np
A=sys.argv[1:];import grade269 as G,mk268 as M,tokenizers
T=tokenizers.Tokenizer.from_file(G.D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');nm=lambda u:f'{"KV"[u//32]}{u%32//4}.{u%4}';N0=4600
Z={}
for l in open(G.D+'E-0194/b/q179t68Xz.jsonl'): r=json.loads(l);Z[r['group']]=r['gen']
def mask(g):
    """tokens of the number read back, in replayed positions: line right in the text, its counter written before"""
    q=Z[g];i=int(g.split('_')[1]);s,P=M.gen(i);txt=T.decode(q);R=G.one(s,P,txt);c=np.cumsum([len(T.decode([t])) for t in q]);st=np.r_[0,c[:-1]];m=np.zeros(len(q),bool);far=m.copy();off=0;seen={}
    lg={}
    for k,(x,_,_) in enumerate(P): lg[k]=k-seen[x] if x in seen else -1;seen[x]=k
    for ln in txt.split('\n'):
        z=G.LN.match(ln)
        if z:
            k=int(z[1])-1
            if 0<=k<len(P) and R[k,4]>0 and lg[k]>0: h=(st<off+z.end(3))&(c>off+z.start(3));m|=h;far|=h&(lg[k]>32)
        off+=len(ln)+1
    assert c[-1]==len(txt);return m,far
def read(p):
    o={}
    for f in sorted(glob.glob(G.D+f'E-0194/b/q179c50V_{p}[0-9]*.jsonl.sx.npz')):
        if '_pk' in f: continue
        z=np.load(f);g=z.files[1].split('_274')[0];m,far=mask(g);v={}
        for a in z.files[1:]:
            x=z[a];v[a.split('_274')[1][:-2]]=x
        o[g]=(v,m,far)
    return o
if __name__=='__main__':
    o=read('y' if A[0]=='A' else 'z');print(len(o),'texts');g0=sorted(o)[0];v,m,far=o[g0];n=len(v['X0'])
    for d in(-1,0,1,2): h=m[N0+d:N0+d+n];x=v['X0'][:len(h),2];print('offset',d,'KL on number tokens %.4f, others %.4f'%(x[h].mean(),x[~h].mean()))
    d=1;n-=1;names=list(v);D=np.array([[o[g][0][a][:n,2][o[g][1][N0+d:N0+d+n]].sum() for a in names] for g in sorted(o)]);F=np.array([[o[g][0][a][:n,2][o[g][2][N0+d:N0+d+n]].sum() for a in names] for g in sorted(o)]);O=np.array([[o[g][0][a][:n,2][~o[g][1][N0+d:N0+d+n]].sum() for a in names] for g in sorted(o)]);ix={a:i for i,a in enumerate(names)}
    print('tokens read back a text',[int(o[g][1][N0:N0+n].sum()) for g in sorted(o)],'far',[int(o[g][2][N0:N0+n].sum()) for g in sorted(o)]);print('gate R = 0:',np.abs(D[:,ix['R']]).max())
    for a in names:
        if a[0]!='u': print(f'{a:3} recall KL a text {D[:,ix[a]].mean():8.3f} ({D[:,ix[a]].mean()/D[:,ix["X0"]].mean():.2f} of X0) | over 32 lines {F[:,ix[a]].mean():7.3f} | other tokens {O[:,ix[a]].mean():7.3f}')
    if A[0]=='A':
        U=[ix[f'u{u}'] for u in range(64)];B=D[:,[ix['X0']]]-D[:,U];b=B.mean(0)/D[:,ix['X0']].mean();r=np.argsort(-b);sys.argv=["x"];import mk274 as K
        print('one unit at 3 bit, share of X0 recall KL removed, best 14:',[(nm(u),round(float(b[u]),3)) for u in r[:14]],'worst',[(nm(u),round(float(b[u]),3)) for u in r[-4:]]);print("X's seven:",[(nm(u),round(float(b[u]),3)) for u in K.X7],'sum %.3f, best seven %.3f, all 64 %.3f'%(b[K.X7].sum(),b[r[:7]].sum(),b.sum()))
        if len(o)==8:
            h=[]
            for t in __import__('itertools').combinations(range(8),4):
                e=[i for i in range(8) if i not in t];q=np.argsort(-B[list(t)].mean(0))[:7];h.append((B[e][:,q].sum(1).mean()-B[e][:,K.X7].sum(1).mean())/D[e][:,ix['X0']].mean())
            print('chosen on four, added up on the other four, minus X7: mean %.3f of X0 [%.3f, %.3f]'%(np.mean(h),min(h),max(h)),'-> stage B' if np.mean(h)>=.1 else '-> NOT run');q=B.sum(0);w=np.argsort(-q);json.dump(dict(H7=w[:7].tolist(),HK=[int(i) for i in w if i<32][:7],HV=[int(i) for i in w if i>=32][:7]),open('../sel274.json','w'))
    else:
        W=np.random.default_rng(0).multinomial(len(o),[1/len(o)]*len(o),10000)
        for a in('H7','HK','HV','r0','r1','r2'): f=lambda w:(w@(D[:,ix['X7']]-D[:,ix[a]]))/(w@D[:,ix['X0']]);v=f(W);print(f'G = (X7 - {a}) / X0 {f(np.ones(len(o))):+.3f} [{np.percentile(v,2.5):.3f}, {np.percentile(v,97.5):.3f}]')
