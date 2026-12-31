"""diff383.py (host): step 383, WHICH heads does our price lower otherwise than GGA+PW's cost, by own half life (feat217.npz, 8-bit law replay) and layer, while the texts live. No GPU."""
import json,numpy as np,glob
S='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/';z=np.load('/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/feat217.npz');print({k:z[k].shape for k in z.files})
H=np.asarray(z['half'] if 'half' in z.files else z['H']).ravel()
B=[(0,8),(8,16),(16,32),(32,64),(64,1e9)];print('heads a half-life bin',[int(((H>=a)&(H<b)).sum()) for a,b in B])
for c in('u50','v50'):
    W={}
    for a in('Op','Og'):
        x=json.load(open(S+f'q179{c}{a}0.json'))['rows'];x=min(x,key=lambda r:r['rid'].replace(a,''));W[a]=x['meta']['tab'],x['rid']
    print(c,W['Op'][1],W['Og'][1]);n=sorted({e[0] for t,_ in W.values() for e in t});g={a:np.full(768,8) for a in W};A={a:np.zeros((768,9)) for a in W}
    for i,t in enumerate(n):
        for a in W:
            for m,e in W[a][0]:
                if m==t:
                    for v,hs in e.get('m',[]): g[a][hs]=v
            if i+1<len(n): A[a][np.arange(768),g[a]]+=n[i+1]-t
        if i in(len(n)//4,len(n)//2,3*len(n)//4,len(n)-3):
            print(' at',t,*(f"{a}: "+' '.join(f"[{lo}-{int(min(hi,999))}] 2b {int((g[a][(H>=lo)&(H<hi)]==2).sum())} 3b {int((g[a][(H>=lo)&(H<hi)]==3).sum())} mean {g[a][(H>=lo)&(H<hi)].mean():.2f};" for lo,hi in B) for a in W),sep='\n   ')
    d=(A['Op'][:,2]-A['Og'][:,2]);print(' head x tokens at 2 bit, thousands, by half life: Op',[int(A['Op'][(H>=a)&(H<b),2].sum()/1e3) for a,b in B],'Og',[int(A['Og'][(H>=a)&(H<b),2].sum()/1e3) for a,b in B])
    print(' by layer Op - Og',(d.reshape(24,32).sum(1)/1e3).round().astype(int).tolist())
