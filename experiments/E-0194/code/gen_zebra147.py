"""gen_zebra147.py OUTDIR SECONDS (step 147; copy of gen_zebra140.py, differences: grids and counts, seed 194147, ids e147-*, 8 processes): new puzzles by gen_zebra194.py unchanged (its make / render, templates, clue-type weights of E-0187), resumable (one file a puzzle under OUTDIR/one) -> OUTDIR/gen.json.
MIX: so that what QUALIFIES (both runs of the original end at 2,048..4,096 tokens) is mixed as the 175 puzzles of N4.json: count = 125 x share of the grid in N4 / yield y of the grid. y from lengths on file (onfile140 + ref140, uncompressed original only): (both runs in the band + .41 x mean in the band) / (2 x items); .41 = both / mean over the 634. 2*2 has 4 spare (its solution grids can repeat old ones)"""
import sys,os,json,random,collections,hashlib,time,multiprocessing as mp
MIX={'2*2':26,'2*3':57,'2*4':73,'2*5':49,'2*6':96,'3*2':45,'3*3':78,'3*4':71,'3*5':5,'4*2':45,'4*3':104,'5*2':94,'6*2':74}
O=os.path.abspath(sys.argv[1]);LIM=float(sys.argv[2]);here=os.path.dirname(os.path.abspath(__file__));SEED=194147;os.environ['E169_MULT']='{"not_in":2.6,"same":0.85,"left_direct":0.8,"right_some":1.35,"between2":0.7,"between1":0.9}'
Z=O+'/../../zebra_fresh194/templates.json';os.makedirs(O+'/one',exist_ok=True)
if __name__=='__main__': json.dump(MIX,open(O+'/mix147.json','w'))
sys.argv=['x',Z,O+'/mix147.json',O+'/gen.json',str(SEED)];sys.path.insert(0,here);import gen_zebra194 as G
J=[(k,g) for k,g in enumerate(g for g,n in sorted(MIX.items()) for _ in range(n))];T0=time.time();f=lambda k:f'{O}/one/{k}.json'
def one(a):
    k,g=a
    if os.path.exists(f(k)) or time.time()-T0>LIM: return
    t=time.time();N,M=map(int,g.split('*'));r=random.Random(f'{SEED}|{g}|{k}');h,c,cl,pos=G.make(r,N,M);p=G.render(r,N,h,c,list(cl))
    json.dump(dict(id=f'e147-{N}x{M}-{k}',size=g,puzzle=p,solution=dict(header=['House']+h,rows=[[str(i+1)]+[x[i] for x in c] for i in range(N)]),n_clues=len(cl),types=dict(collections.Counter(x[0] for x in cl)),sec=round(time.time()-t,1)),open(f(k)+'.part','w'));os.replace(f(k)+'.part',f(k))
if __name__=='__main__':
    assert G.MIX==MIX
    with mp.Pool(8) as q: list(q.imap_unordered(one,random.Random(0).sample(J,len(J)),chunksize=1))
    d=[k for k,_ in J if os.path.exists(f(k))];print('made',len(d),'of',len(J),round(time.time()-T0),'s')
    if len(d)==len(J):
        R=[json.load(open(f(k))) for k in d];json.dump(R,open(O+'/gen.json','w'));S=collections.defaultdict(list);[S[r['size']].append((r['n_clues'],r['sec'])) for r in R]
        print('GENERATED',{k:(len(v),round(sum(a for a,_ in v)/len(v),1),max(b for _,b in v)) for k,v in S.items()},'sha',hashlib.sha256(json.dumps([r['puzzle'] for r in R]).encode()).hexdigest()[:16])
