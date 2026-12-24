"""an58.py: step 58 follow-up, no GPU. By band of layers: what HX1017 and DB7 (and F1, A1) buy: bits, published damage, closing effect, loss of old content, collected (a), weak writes (b,c) from the uniform-width laws; then the heads of 16-23 where the two differ"""
import sys
R0='/SSD/actquant_rloop/work/rloop/experiments/E-0194/code/';s=open(R0+'mk39.py').read();a_=sys.argv;sys.argv=['x','dry'];exec(s[s.index('import numpy'):s.index("at=lambda")]);sys.argv=a_
C=R+'E-0191/out/coef/';lay=np.arange(768)//32;mem=np.load(C+'RES16.npz')['mem'].ravel();print('RES16',{k:v.shape for k,v in np.load(C+'RES16.npz').items()});q=np.load(C+'U2_lin.npz');print('lin',{k:v.shape for k,v in q.items()})
U=[np.load(C+f'U{w}_lin.npz') for w in BW];G=lambda k:np.stack([u[k].ravel() for u in U],1).astype(float);a,b,c=G('a'),G('b'),G('c');L=1-np.exp(np.minimum(a,0)*np.minimum(mem,16384)[:,None]);bw=np.array(BW)
wd=lambda f:(lambda p:np.searchsorted(bw,np.concatenate([np.asarray(p[k][0]) for k in sorted(p)]).astype(int)))(torch.load(R+f,weights_only=False,map_location='cpu')['plan'])
W={n:wd(f) for n,f in dict(HX='E-0183/plans/HX1017.pt',DB7='E-0189/plans/DB7.pt',F1='E-0194/F1.pt',F3='E-0194/F3.pt',A1='E-0194/A1.pt').items()};at=lambda A,n:A[np.arange(768),W[n]]
for x,y in((0,1),(1,11),(11,16),(16,24)):
    m=(lay>=x)&(lay<y);lg=m&(mem>40);print(f'## layers {x}-{y-1}')
    for n in W: print('  %-4s mean bits %.2f slow heads %.2f | two-bit %d | damage %.3f | E %+.2f | loss slow %.1f | weak b %.3f c %.3f'%(n,bw[W[n]][m].mean(),bw[W[n]][lg].mean(),(bw[W[n]]==2)[m].sum(),at(dm,n)[m].sum(),at(e,n)[m].sum(),at(L,n)[lg].sum(),at(b,n)[m].mean(),at(c,n)[m].mean()))
m=np.where((lay>=16)&(bw[W['HX']]!=bw[W['DB7']]))[0];o=m[np.argsort(-np.abs(at(dm,'DB7')-at(dm,'HX'))[m])];print('differ in 16-23',len(m),'HX more bits',(bw[W['HX']]>bw[W['DB7']])[m].sum())
for h in o[:40]: print((h//32,h%32),'mem %.0f'%mem[h],'bits HX %d DB7 %d F1 %d'%tuple(bw[W[n]][h] for n in('HX','DB7','F1')),'loss %.2f %.2f'%(at(L,'HX')[h],at(L,'DB7')[h]),'damage %.3f %.3f'%(at(dm,'HX')[h],at(dm,'DB7')[h]),'E %+.2f %+.2f'%(at(e,'HX')[h],at(e,'DB7')[h]))
for n in((22,13),(18,8)): h=n[0]*32+n[1];print(n,{k:int(bw[W[k]][h]) for k in W},'mem %.0f'%mem[h],'loss by width',L[h].round(2),'dmg',dm[h].round(4),'E',e[h].round(3))
