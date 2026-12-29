"""read288.py [ref]: read285.py with step 288's arm P in the place of K; X from step 285 (same texts, same given tokens). ref (windows end at the reference's own cut) is the frozen reading"""
import json,sys,numpy as np,os
REF=sys.argv[1:]==["ref"]
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/q179c50V_h285_';I=json.load(open('../info285.json'));I.update({k.replace('_288P','_285K'):v for k,v in json.load(open('../info288.json')).items() if '_288P' in k});LIM=dict(N4=5120,N8=12288);V={}
for k in range(1,9):
    f=D+f'{k}.jsonl.sx.npz'
    if not os.path.exists(f): print('missing',k);continue
    z=np.load(f)
    for n in z.files:
        if '_285' in n: q,a=n[:-2].split('_285');V.setdefault(a,{})[q]=z[n][:,2].astype(float) if a[0]!='K' else None
    f=D+f'p{k}.jsonl.sx.npz'
    if not os.path.exists(f): print('missing p',k);continue
    z=np.load(f)
    for n in z.files:
        if '_288P' in n: q,a=n[:-2].split('_288P');V.setdefault('K'+a,{})[q]=z[n][:,2].astype(float)
o=[];ok=[];st=[];de=[];g=np.random.default_rng(0)
def ci(x): b=x[g.integers(0,len(x),(20000,len(x)))].mean(1);return np.exp([x.mean(),*np.quantile(b,(.025,.975))])
for c in('N4','N8'):
    for r in(50,60):
        t=f'{c}_{r}';X,K=V['X'+t],V['K'+t];R=[];S=[];af=[];W=[]
        for q in sorted(X):
            ex,tx=I[f'{q}_285X{t}#1'];ek,tk=I[f'{q}_285K{t}#1'];rc=I[f'{q}_285R#1'][1] if REF else 1<<30;ex,ek=min(ex,rc),min(ek,rc);e=min(ex,ek,LIM[c]);s=min(tx,tk)
            if max(tx,tk)>=e-1: continue
            a,b=X[q][s:e].sum(),K[q][s:e].sum();R.append(np.log(b/a));S.append((a,b));W.append([[v[u:u+512].mean() if u+512<=e else np.nan for u in range(s,s+5*512,512)] for v in(X[q],K[q])])
            if ek>ex and min(ek,LIM[c])>ex+64: af.append((K[q][ex:min(ek,LIM[c])].mean(),X[q][max(s,ex-512):ex].mean(),K[q][max(s,ex-512):ex].mean(),min(ek,LIM[c])-ex))
        R=np.array(R);S=np.array(S);m,l,h=ci(R);o.append(f'{c} .{r}: P / X = {m:.2f} [{l:.2f}, {h:.2f}] ({len(R)} texts, K lower in {(R<0).sum()}); means {S[:,0].mean():.1f} -> {S[:,1].mean():.1f} nats a text')
        W=1e3*np.nanmean(np.array(W),0);o.append('   m nats a token by 512 after the first step: X '+' '.join(f'{v:.1f}' for v in W[0])+' | K '+' '.join(f'{v:.1f}' for v in W[1]))
        if af: a=np.mean(af,0);o.append(f'   K after X\'s end ({len(af)} texts, {a[3]:.0f} tokens): {1e3*a[0]:.1f} m nats a token; the 512 tokens before: X {1e3*a[1]:.1f}, K {1e3*a[2]:.1f}')
        ok.append(h<1.10)
        if r==50: st.append(m<=.85 and h<1);de.append(l>1.10)
o.append('FROZEN RULE: '+('DEAD' if any(de) else 'GOES ON TO ANSWERS'+(', STRONG' if all(st) else '') if all(ok) else 'BETWEEN: one repair of the cause'))
print('\n'.join(o));open('../read288.txt' if REF else '../read288a.txt','w').write('\n'.join(o)+'\n')
