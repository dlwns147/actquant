"""hz390.py CAP A B .. (host; p188): FIRST corruption of a counter that is still right, counters of step 388/390. A counter is alive until its first line that is not right by a RECALL slip (cause r), a wrong copy of op / sum (o), or a missing line (m). hazard = first corruptions by cause a 100 alive lines; early / late half of the text; by lag. Share of right lines after a first corruption is printed (0 = right lines ARE exposure)"""
import json,sys,numpy as np,tokenizers,mk318c as S,grade269 as G
c,*A=sys.argv[1:];T=tokenizers.Tokenizer.from_file(G.D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');NI,n=100,720;I=[S.gen(i) for i in range(NI)];W=np.random.default_rng(0).multinomial(NI,[1/NI]*NI,20000);H={}
for a in A:
    o={int(r['rid'].split('_')[1]):r for r in map(json.loads,open(G.D+f'E-0194/b/q179kr{c}{a}.jsonl'))};E=np.zeros((NI,2,2));K=np.zeros((NI,2,3));L=np.zeros((NI,2,2));back=tot=0
    for i in range(NI):
        R=G.one(*I[i],T.decode(o[i]['gen']));P=I[i][1];dead=set()
        for j,p in enumerate(P):
            q=p[0];h=int(j>=n//2);ok=R[j,4]>0;tot+=ok
            if q in dead: back+=ok;continue
            g=int(R[j,5]>=16);E[i,h,g]+=1
            if not ok:
                dead.add(q);k=2 if R[j,3] else 0 if R[j,0] else 1;K[i,h,k]+=1
                if k==0:L[i,h,g]+=1
    H[a]=(E,K,L);print(a,'right lines after a first corruption %d of %d'%(back,tot),'| alive lines %d'%E.sum(),'| first corruptions recall / copy / missing',K.sum((0,1)).astype(int).tolist(),'| a 100 alive lines, first half, second half',*(np.round(100*K[:,h].sum(0)/E[:,h].sum(),2).tolist() for h in (0,1)),'| recall lag<16 >=16 %.2f %.2f'%tuple(100*L.sum((0,1))/E.sum((0,1))))
a=A[0]
for b in A[1:]:
    def r(x,h): return (W@x[1][:,h,0])/(W@x[0][:,h].sum(1)),x[1][:,h,0].sum()/x[0][:,h].sum()
    print(a,'/',b,*(f'{n_} half recall hazard ratio %.2f [%.2f, %.2f]'%(r(H[a],h)[1]/r(H[b],h)[1],*np.percentile(r(H[a],h)[0]/r(H[b],h)[0],(2.5,97.5))) for h,n_ in enumerate(('first','second'))))
