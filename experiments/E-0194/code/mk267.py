"""mk267.py (host): step 267, the same 100 ToM texts as step 266 (one sample, same seeds, natural end)
 Xy   8-bit state by X's rule, KV 2 bit from the prompt's end: the fourth cell of Z / D / E (review 1229-1545 D2); no cap
 CONTEST AT EQUAL REACH (review D1): one cap a text, the least at which PM-KVQ on a fixed 8-bit state (N) holds p + 11,264 tokens (longest reference 10,345), so no arm is cut before its answer can be whole; differences are then content, not reach
 Xq   our method X under that cap    Xs   X with state heads shuffled, layer-0 heads 16, 17 kept (one permutation, seed 2670)    Np   N = PM-KVQ 4 > 3 > 2, plain 8-bit state (settled baseline)
 GGA+PW fixed split at this cap: KV 2 bit and an 8-bit state = arm C of step 266, not run twice
FROZEN before any output of 266 or 267: read by grade266f.py (slips a 100 required steps first, right of required beside), rows with ended below 95 % told as reach. Run only if 266 shows content loss (E - B: slips' lower end > 0). ALLOCATION PAYS IN CONTENT if Xq - Np slips upper end < 0; OUR RANKING if Xq - Xs upper end < 0; else: head-level choice does not move content here
Forecast (lead): Xq = Np within 1 slip a 100, Xs worse"""
import json,os,sys,numpy as np,sched179 as S
from verify179 import walk
import mk179 as K9
SP=K9.SP+'/';H=os.path.dirname(os.path.abspath(__file__));rd=lambda n:json.load(open(SP+n+'.json'));J=lambda t:json.loads(json.dumps(t))
def put(n,d): f=SP+n+'.json';assert not os.path.exists(f);json.dump(d,open(f,'w'))
def ren(r,a): r=J(r);r['rid']=r['rid'].rsplit('_',1)[0]+'_79t66'+a;r['meta']['arm']='d79t66'+a;r['meta']['label']='step267';return r
E,Z,B=rd('q179t66Xe'),rd('q179t66Xz'),rd('q179t66B');hN={k:v for k,v in rd('q179b60N0').items() if k!='rows'};R=[]
for r in E['rows']:
    r=ren(r,'Xy');r['meta']['tab']=[[n,{k:v for k,v in e.items() if k!='m'}] for n,e in r['meta']['tab']];assert all(set(e)=={'l'} for n,e in r['meta']['tab']);R.append(r)
put('q179t66Xy',dict({k:v for k,v in E.items() if k!='rows'},rows=R))
x,_=S.load(S.O+'p179h_k1');st,kv=S.prices(x,np.arange(32));m=S.menu(H+'/cells_all.npz',[]);o=[h for h in range(768) if h not in(16,17)];P=dict(zip(o,np.random.default_rng(2670).permutation(o).tolist()));P.update({16:16,17:17});assert sorted(P.values())==list(range(768))
X,Q,N,done,I=[],[],[],{},[]
for rz,rb in zip(Z['rows'],B['rows']):
    p=len(rz['prompt_ids']);assert rz['prompt_ids']==rb['prompt_ids'] and rz['seed']==rb['seed'];nb=(p+11264)//128+1;M=K9.UB+K9.WIN+K9.T1+8*nb*K9.PQ[2]
    if p not in done:
        e,end=S.solve('Q',M,p,12288,st,kv,m,0);t=J(S.table(e,'Q'));t2=[[n,{a:([[w,sorted(P[h] for h in g)] for w,g in v] if a=='m' else v) for a,v in d.items()}] for n,d in t];y,y2=(walk(J(q),p,p+12288,M,every=False) for q in(t,t2));assert y==y2 and max(y)>=p+11264
        full=K9.UB+K9.WIN+((p+11264)//128)*K9.kvb(1,[4]*64);w=np.full(768,8)
        for n,k,i,b in e:
            if k=='s': w[i]=b
        ku=sum(k=='k' for n,k,i,b in e) if False else None
        done[p]=(t,t2);last=y[max(y)];I.append((M/full,max(y)-p,w.mean(),*last[2]))
    for L,a,t in((X,'Xq',done[p][0]),(Q,'Xs',done[p][1])): r=ren(rz,a);r['meta'].update(M=M,tab=t);L.append(r)
    r=ren(rb,'Np');q=r['meta'];[q.pop(k,None) for k in('kvw','state')];q.update(j='PMK',plan='U8',M=M,pmk=dict(fin=[2]*8,nb=nb));w=K9.walk(r,p+12288);assert max(w)>=p+11264;N.append(r)
hX={k:v for k,v in Z.items() if k!='rows'};put('q179t66Xq',dict(hX,rows=X));put('q179t66Xs',dict(hX,rows=Q));put('q179t66Np',dict(hN,mf=100,rows=N))
print('median: cap / nothing lowered at p + 11,264, tokens X holds, mean state bits at its end, KV units at 4 / 3 / 2 there:',np.median(np.array(I),0).round(3))
