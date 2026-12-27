"""laycmp183.py OLD NEW (texts of lay180.py): is every sum that decides a bit made in the same order? A sum's order = spread of the summed axis (per thread, lanes, warps)."""
import re,sys
def rd(f):
    D={};c=None
    for l in open(f):
        m=re.match(r'== (\w+) BC (\d+)',l)
        if m: c=D.setdefault((m[1],int(m[2])),[])
        elif l.startswith('    ') and 'tensor<' in l and c is not None:
            sl='slice' in l;s=re.search(r'tensor<([\dx]+)x(\w\d+)',l);v=[eval(x) for x in re.findall(r'\[[\d, ]+\]',l)][:3];c.append((s[1],s[2],v,sl))
    return D
def sp(e,ax):
    n,_,v,sl=e
    if sl or 'x' not in n: v=[[x[0]] for x in v];ax=0
    return tuple(x[ax] for x in v)
A,B=rd(sys.argv[1]),rd(sys.argv[2]);bad=0
f=lambda L:[e for e in L if e[1]=='f32']
for b in(2,3,4,6,8):
    s,c,r=f(A['_sts',b]),f(A['_comp',b]),f(A['_rsr',b]);k1,k2=f(B['k1',b]),f(B['k2',b])
    t=[*c[:7],*[e for e in c[7:] if e[3]]];T=[*t,*r]      # _comp: norm, t, 5 sums over columns, (t again), 5 sums over rows
    a1=[0,0,1,1,1,1,1,0,0,0,0,0,0,0]+([1,0,0,0] if b==2 else [1,0,0,0])+[0]*9;a2=[0,0,1,1,1,1,1]+[0]*9
    for nm,x,y,ax in(('k1',s,k1,a1),('k2',T,k2,a2)):
        if len(x)!=len(y): print(nm,b,'number of sums',len(x),len(y));bad+=1;continue
        for i,(p,q) in enumerate(zip(x,y)):
            if sp(p,ax[i])!=sp(q,ax[i]) or p[0]!=q[0]: print(nm,'BC',b,'sum',i,p,q);bad+=1
x,y=f(A['_sts',32]),f(B['f32',32])
if [sp(e,0) for e in x]!=[sp(e,0) for e in y]: print('f32',x,y);bad+=1
print('laycmp183',bad,'differ')
