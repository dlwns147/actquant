"""gen_zebra151.py OUTDIR SECONDS (step 151b; copy of gen_zebra147.py, only grids, counts, seed 194151, ids e151-*): puzzles of 5 to 6 houses for F16. count = about 125 x share of the grid in the puzzles of N16 / share of the grid that met the N16 band in ref140 (.10 .22 .50 .35 .21 .37), uncompressed original only"""
import sys,os,json,random,collections,hashlib,time,multiprocessing as mp
MIX={'5*3':46,'5*4':85,'5*5':72,'5*6':64,'6*3':64,'6*4':85}
O=os.path.abspath(sys.argv[1]);LIM=float(sys.argv[2]);here=os.path.dirname(os.path.abspath(__file__));SEED=194151;os.environ['E169_MULT']='{"not_in":2.6,"same":0.85,"left_direct":0.8,"right_some":1.35,"between2":0.7,"between1":0.9}'
Z=O+'/../../zebra_fresh194/templates.json';os.makedirs(O+'/one',exist_ok=True)
if __name__=='__main__': json.dump(MIX,open(O+'/mix151.json','w'))
sys.argv=['x',Z,O+'/mix151.json',O+'/gen.json',str(SEED)];sys.path.insert(0,here);import gen_zebra194 as G
J=[(k,g) for k,g in enumerate(g for g,n in sorted(MIX.items()) for _ in range(n))];T0=time.time();f=lambda k:f'{O}/one/{k}.json'
def one(a):
    k,g=a
    if os.path.exists(f(k)) or time.time()-T0>LIM: return
    t=time.time();N,M=map(int,g.split('*'));r=random.Random(f'{SEED}|{g}|{k}');h,c,cl,pos=G.make(r,N,M);p=G.render(r,N,h,c,list(cl))
    json.dump(dict(id=f'e151-{N}x{M}-{k}',size=g,puzzle=p,solution=dict(header=['House']+h,rows=[[str(i+1)]+[x[i] for x in c] for i in range(N)]),n_clues=len(cl),types=dict(collections.Counter(x[0] for x in cl)),sec=round(time.time()-t,1)),open(f(k)+'.part','w'));os.replace(f(k)+'.part',f(k))
if __name__=='__main__':
    assert G.MIX==MIX
    with mp.Pool(8) as q: list(q.imap_unordered(one,random.Random(0).sample(J,len(J)),chunksize=1))
    d=[k for k,_ in J if os.path.exists(f(k))];print('made',len(d),'of',len(J),round(time.time()-T0),'s')
    if len(d)==len(J):
        R=[json.load(open(f(k))) for k in d];json.dump(R,open(O+'/gen.json','w'));S=collections.defaultdict(list);[S[r['size']].append((r['n_clues'],r['sec'])) for r in R]
        print('GENERATED',{k:(len(v),round(sum(a for a,_ in v)/len(v),1),max(b for _,b in v)) for k,v in S.items()},'sha',hashlib.sha256(json.dumps([r['puzzle'] for r in R]).encode()).hexdigest()[:16])
