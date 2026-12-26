"""mk140.py (host or container): step 140, the arms on one length class with a memory limit that binds for EVERY item: M = the bytes of the lowest plan (HX1017 state, KV 2 bit throughout) at the item's own prompt + L tokens (+ 32,768 B, PM-KVQ's extra token).
  go CLASS (N4 | N8 | N16): panel140/CLASS.json x 2 seeds -> specs bd40<c>{S,O,P,U}_{00..}, c = a (N4), b (N8), c (N16); first half of the parts = seed 1, second half = seed 2. Walks every ledger first
  S SPs static 2 bit | O LzO KV 3 bit, oldest to 2 bit when full | P PMK PM-KVQ 16>8>4>2 | U LzU as O, state 8 bit + queue first, once to HX1017 when all KV is at 2 bit.  S O P = joint138.py, U = joint139us.py, all by run140.sh
  check SPEC..: OUT.j107.npz against the formulas (mk138b.sim, mk139u.simU) at every token
  end ARM: texts ended inside the thinking, end token -> </think>, then free to the cap -> e35_d40ARM (ARM = aS ..)"""
import json,os,sys,glob
import mk138b as K,mk139u as U
R=K.R;E=K.E;blk=K.blk;PB,WIN,B2,T1=K.PB,K.WIN,K.B2,K.T1;PAN=E[:-2]+'panel140/';CL=dict(N4=('a',5120,50),N8=('b',12288,50),N16=('c',24576,25));J=dict(S='SPs',O='LzO',P='PMK',U='LzU')
cap=lambda p,L:PB+WIN+T1+B2*blk(p+L)
def simS(p,end,m): return {n:(False,blk(n),PB+WIN+B2*blk(n)) for n in range(p+1,end+1)}
def sim(a,p,end,m,nb): return dict(S=lambda:simS(p,end,m),O=lambda:K.simO(p,end,m),P=lambda:K.simP(p,end,[2]*8,nb),U=lambda:U.simU('LzU',p,end,m,PB,B2))[a]()
def head(a): return dict(plan='U8',cmp='U8u',ub=U.UB,plan2='HX1017',cmp2='HX1017_u2',pb=PB,mode='gen',kv2='signed',cvt='slope') if a=='U' else dict(plan='HX1017',cmp='HX1017_u2',mode='gen',pb=PB,kv2='signed',cvt='slope')
rng=lambda v:(lambda v:f'{min(v)} to {max(v)}, median {v[len(v)//2]}, {len(v)} items' if v else 'never')(sorted(x for x in v if x>0))
def go(n):
    c,L,mf=CL[n];X=json.load(open(PAN+n+'.json'));X=X if isinstance(X,list) else X['items'];assert len({x['group'] for x in X})==len(X);T=[]
    F={a:{} for a in J}
    for x in X:
        p=len(x['prompt_ids']);m=cap(p,L);nb=blk(p+L);assert K.program(m,nb)==0,p
        for a in J: f=sim(a,p,p+L,m,nb);assert None not in f.values() and max(v[-1] for v in f.values())<=m,(a,x['group']);F[a][x['group']]=f
    M=[cap(len(x['prompt_ids']),L) for x in X];print(n,len(X),'items, tokens to',L,'; limit',min(M),'to',max(M),'B; every plan fits at every token')
    g=lambda a,f:[next((k-len(x['prompt_ids']) for k,v in F[a][x['group']].items() if f(v)),0) for x in X]
    print(' written tokens at the first lowering: O',rng(g('O',lambda v:v[1])),'| U KV',rng(g('U',lambda v:v[1])),'| U state',rng(g('U',lambda v:not v[0])),*[f'| P all layers <= {w} bit '+rng(g('P',lambda v,w=w:max(v[0])<=w)) for w in(8,4,2)])
    X=sorted(X,key=lambda x:len(x['prompt_ids']));k=-(-len(X)//mf)
    for a in J:
        for s in(1,2):
            for i in range(k):
                o=[]
                for x in X[i::k]:
                    p=len(x['prompt_ids']);m=dict(item=x['item'],idx=x['idx'],task=x['task'],gold=x['gold'],label='step140',plan='HX1017',bin=n,level=x['level'],subject=x['subject'],arm=f'd40{c}{a}',j=J[a],M=cap(p,L),last=p+L,len1=x['len1'],len2=x['len2'])
                    if a=='P': m['pmk']=dict(fin=[2]*8,nb=blk(p+L))
                    o.append(dict(rid=f"{x['group']}_40{c}{a}{s}",group=x['group'],prompt_ids=x['prompt_ids'],hist=[],kind='Q',t_b=1,actions=[],sched=[[1,['rsr']]],after='free',seed=1400000*s+int(x['idx'])%1000000,n_end=L,klref=None,meta=m))
                q=f'bd40{c}{a}_{(s-1)*k+i:02d}';json.dump(dict(head(a),rows=o),open(R+q+'.json','w'))
        print(f'bd40{c}{a}_00..{2*k-1:02d}',[len(X[i::k]) for i in range(k)],'rows a part, twice')
def check(q,d):
    for r,x in enumerate(d['rows']):
        m=x['meta'];a=next(k for k,v in J.items() if v==m['j']);p=len(x['prompt_ids']);la=int(q['last'][r]);F=sim(a,p,la,m['M'],m.get('pmk',{}).get('nb'))
        for n in range(p+1,la+1):
            assert q['ledger'][r,n]==F[n][-1]<=m['M'],(x['rid'],n,int(q['ledger'][r,n]),F[n]);assert (q['pw'][r,n].tolist()==F[n][0]) if a=='P' else q['n2'][r,n]==F[n][1],(x['rid'],n)
        if a=='U': assert int(q['state'][r])==U.ev(F)[1],(x['rid'],int(q['state'][r]))
def end(a):
    o=[];N=0;TE=K.K7.TE
    for f in sorted(glob.glob(R+f'bd40{a}_[0-9][0-9].json')):
        n=os.path.basename(f)[:-5];d=json.load(open(f));h_=E+n[1:]+'.jsonl';open(h_+'.info.json');S={x['rid']:x for x in d['rows']};Z={r['rid']:r for r in K.K7.slim(h_)};assert set(Z)==set(S)
        for g,x in S.items():
            h=list(Z[g]['gen']);N+=1;assert Z[g]['stopped'] or len(h)==x['n_end']
            if not Z[g]['stopped'] or TE in h: continue
            assert h[-1] in(248046,248044);h[-1]=TE;x.update(rid=x['rid']+'e',hist=h,t_b=len(h));o.append(x)
    print(a,len(o),'of',N,'ended inside the thinking')
    if o: json.dump(dict(head(a[1]),rows=o),open(R+f'e35_d40{a}.json','w'))
if __name__=='__main__':
    w=sys.argv[1]
    if w=='check':
        import numpy as np;bad=0
        for n in sys.argv[2:]:
            try: check(dict(np.load(E+(n[1:] if n[0]=='b' else n)+'.jsonl.j107.npz').items()),json.load(open(R+n+'.json')));print(n,'ledger, widths and switches equal the formulas at every token, never over the limit PASS')
            except AssertionError as e: print(n,'against the formula FAIL',e);bad=1
        sys.exit(bad)
    dict(go=go,end=end)[w](sys.argv[2])
