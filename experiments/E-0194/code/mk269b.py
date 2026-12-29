"""mk269b.py (host) = mk269.py at the caps the user settled (.50, .60): step 269b, the allocation contest on CONTENT: the 100 interleaved-counter texts of step 268 (one sample, same seeds, natural end), two caps
 cap E  the least at which PM-KVQ on a fixed 8-bit state holds p + 7,680 tokens (longest true answer 7,031): nobody is cut, differences are content      cap T  .55 of the memory with nothing lowered at p + 7,031: ours lasts 7,309 new tokens, PM-KVQ about 5,260, so reach counts too
 X = our method    S = X with state heads shuffled, layer-0 heads 16, 17 kept (seed 2670)    N = PM-KVQ 4 > 3 > 2 on a plain 8-bit state (settled baseline). GGA+PW split at cap E: 8-bit state, KV 2 = arm C of step 268, not run twice
FROZEN before any output of these arms (known: A 2.80, Z 3.22, D 6.47 slips with 86 % missing): grade269 = grade268's rules. Cap E: ALLOCATION PAYS IN CONTENT if X - N recall slips upper end < 0 AND right lower end > 0; COSTS if the reverse of either is shown; OUR RANKING if X - S right lower end > 0. Cap T: right of required (cut lines = not right), with the part before N's last token beside
Forecast (lead): cap E X below N (its state falls to about 5 bits, 180 heads at 2 bit; N keeps 8 bit and has KV 2 bit only late); cap T X above N by reach"""
import json,os,sys,numpy as np,sched179 as S
from verify179 import walk
import mk179 as K9
SP=K9.SP+'/';H=os.path.dirname(os.path.abspath(__file__));rd=lambda n:json.load(open(SP+n+'.json'));J=lambda t:json.loads(json.dumps(t))
def ren(r,a): r=J(r);r['rid']=r['rid'].rsplit('_',1)[0]+'_79t69'+a;r['meta']['arm']='d79t69'+a;r['meta']['label']='step269';return r
Z,B=rd('q179t68Xz'),rd('q179t68B');hN={k:v for k,v in rd('q179b60N0').items() if k!='rows'};hX={k:v for k,v in Z.items() if k!='rows'}
x,_=S.load(S.O+'p179h_k1');st,kv=S.prices(x,np.arange(32));m=S.menu(H+'/cells_all.npz',[]);o=[h for h in range(768) if h not in(16,17)];P=dict(zip(o,np.random.default_rng(2670).permutation(o).tolist()));P.update({16:16,17:17})
p=len(Z['rows'][0]['prompt_ids']);assert {len(r['prompt_ids']) for r in Z['rows']+B['rows']}=={p};full=K9.UB+K9.WIN+((p+7031)//128)*K9.kvb(1,[4]*64);nbE=(p+7680)//128+1
for c in 'HK':  # step 269b: the settled caps, H = .50, K = .60 (user 12-29 17:0x)
    M=K9.UB+K9.WIN+K9.T1+8*nbE*K9.PQ[2] if c=='E' else int((.5 if c=='H' else .6)*full);nb=int((M-K9.UB-K9.WIN-K9.T1)//(8*K9.PQ[2]))
    e,end=S.solve('Q',M,p,12288,st,kv,m,0);t=J(S.table(e,'Q'));t2=[[n,{a:([[w,sorted(P[h] for h in g)] for w,g in v] if a=='m' else v) for a,v in d.items()}] for n,d in t];y,y2=(walk(J(q),p,p+12288,M,every=False) for q in(t,t2));assert y==y2
    N=[]
    for rb in B['rows']:
        r=ren(rb,'N'+c);q=r['meta'];[q.pop(k,None) for k in('kvw','state')];q.update(j='PMK',plan='U8',M=M,pmk=dict(fin=[2]*8,nb=nb));N.append(r)
    w=K9.walk(N[0],p+12288);print('cap',c,'%.3f of nothing lowered'%(M/full),'X, S hold',max(y)-p,'N holds',max(w)-p,'new tokens')
    for a,h,L in(('X'+c,hX,None),('Xs'+c,hX,None),('N'+c,dict(hN,mf=100),N)):
        if L is None:
            L=[]
            for rz in Z['rows']: r=ren(rz,a);r['meta'].update(M=M,tab=t if a[0]=='X' else t2);L.append(r)
        f=SP+f'q179t69{a}.json';assert not os.path.exists(f);json.dump(dict(h,rows=L),open(f,'w'))
