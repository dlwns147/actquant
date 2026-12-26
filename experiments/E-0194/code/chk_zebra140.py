"""chk_zebra140.py OUTDIR: independent check of the puzzle TEXTS: the clues are parsed from the rendered text (parser of build_zebra_items194.py) and solved again by z3: exactly one solution and equal to the gold grid"""
import sys,json,re,multiprocessing as mp,z3
D=sys.argv[1];import os;src=open(os.path.dirname(os.path.abspath(__file__))+'/build_zebra_items194.py').read()
G=json.load(open(D+'/gen.json'));T=json.load(open(D+'/../../zebra_fresh194/templates.json'))
s=src[src.index("ORDW ="):src.index("    perms = list(")].replace("json.load(open(f'{D}/templates.json'))",'T')+'    return N,vals,cons\n';import itertools;exec(s)
def one(i):
    N,V,C=count_solutions(G[i]);X={(c,v):z3.Int(f'{c}|{v}') for c,l in enumerate(V) for v in l};S=z3.Solver();S.add([z3.And(x>=1,x<=N) for x in X.values()]);S.add([z3.Distinct(*[X[c,v] for v in l]) for c,l in enumerate(V)])
    for t,a,b in C:
        a=X[a];b=b if isinstance(b,int) else X[b];d=b-a;S.add(dict(**{'in':a==b},not_in=a!=b,same=a==b,left_direct=d==1,left_some=d>0,right_some=d<0,next=z3.Or(d==1,d==-1),between1=z3.Or(d==2,d==-2),between2=z3.Or(d==3,d==-3))[t])
    gold=[X[c,v]==j+1 for c,l in enumerate(V) for j,v in enumerate(l)];S.push();S.add(gold);a=S.check()==z3.sat;S.pop();S.add(z3.Not(z3.And(gold)));return a and S.check()==z3.unsat and len(C)==G[i]['n_clues']
if __name__=='__main__':
    with mp.Pool(4) as q: r=q.map(one,range(len(G)),chunksize=4)
    print('gold is the one solution of the text:',sum(r),'of',len(G));assert all(r);open(D+'/UNIQUE_OK','w').write(str(len(G)))
