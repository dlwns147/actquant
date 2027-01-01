"""read406.py (host; step 406): frozen reading of mk406.py, written before output. Cells apart, an item's four draws (two at 4K (a)) together, 97.5 % a contrast"""
import json,numpy as np
B='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/side_q179';g=np.random.default_rng(0)
def rows(c,a): r=json.load(open(B+f'{c}50{a}.json'))['rows'];assert len(r)==400,(c,a);return r
R={(c,a):rows(c,a) for c in 'ur' for a in('Og','Ov','Ol','Om','Ot','Ou')};A={'Og':('Og','Ov'),'Ol':('Ol','Om'),'Ot':('Ot','Ou')};N={'u':'8K','r':'4K'}
J={c:sorted({i[:-2] for i in R[c,'Og']}) for c in 'ur'};T={c:np.array([R[c,'Og'][j+'#1']['task'] for j in J[c]]) for c in 'ur'}
m=lambda c,w,k='right',h=10**9:100*np.array([np.mean([R[c,a][j+s][k]*(R[c,a][j+s]['n']<=h) for a in w for s in('#1','#2')]) for j in J[c]],float)
I={c:g.integers(len(J[c]),size=(20000,len(J[c]))) for c in 'ur'};q=lambda c,d,p=1.25:np.percentile(d[I[c]].mean(1),(p,100-p));f=lambda c,d,p=1.25:'%+.2f [%.2f, %.2f]'%(d.mean(),*q(c,d,p))
for c in 'ur':
    print(N[c],'right, each pair of draws',{a:tuple(round(m(c,(w,)).mean(),1) for w in A[a]) for a in A},'ended, all',{a:round(m(c,A[a],'stopped').mean(),1) for a in A})
    for a,b in(('Og','Ol'),('Ot','Ol'),('Ot','Og')):
        d=m(c,A[a])-m(c,A[b]);z=[(R[c,x][j+s]['right'],R[c,y][j+s]['right'],np.log(R[c,x][j+s]['n']/R[c,y][j+s]['n'])) for x,y in zip(A[a],A[b]) for j in J[c] for s in('#1','#2') if R[c,x][j+s]['stopped'] and R[c,y][j+s]['stopped']]
        print('  ',a,'-',b,f(c,d),'| first draws',f(c,m(c,A[a][:1])-m(c,A[b][:1])),'| new draws',f(c,m(c,A[a][1:])-m(c,A[b][1:])),'| maths %+.1f puzzles %+.1f'%tuple(d[T[c]==t].mean() for t in('math','zebra')),'| both ended %d: right %.1f / %.1f, tokens ratio %.3f'%(len(z),100*np.mean([x[0] for x in z]),100*np.mean([x[1] for x in z]),np.exp(np.mean([x[2] for x in z]))))
d=m('r',('Ov',))-m('r',('Om',));print('(a) NOISE: new 4K draws Og - Ol',f('r',d),'->','the reversal was noise' if d.mean()>=0 else 'the sign stays')
def v(c,d): l,u=q(c,d);return 'HOLDS' if d.mean()>=3 and l>0 else 'DEAD' if u<3 else 'OPEN'
b=m('u',A['Ot'])-m('u',A['Ol']);e=m('r',A['Ot'])-m('r',A['Og']);print('(b) NEEDLESS HOLD 8K Ot - Ol',f('u',b),'->',v('u',b));print('(c) HORIZON 4K Ot - Og',f('r',e),'->',v('r',e))
x,y=(m(c,A['Ot'])-m(c,A['Ol']) for c in 'ur');h=x[I['u']].mean(1)-y[I['r']].mean(1);print('interaction (Ot - Ol) 8K - 4K %+.2f [%.2f, %.2f]'%(x.mean()-y.mean(),*np.percentile(h,(1.25,98.75))))
