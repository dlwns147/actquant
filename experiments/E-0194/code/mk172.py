"""mk172.py (host or container; python3): baseline P8 (step 172) = PM-KVQ with 4 > 3 > 2 on a state fixed at 8 bit + PW (U8 + U8h), driver ref172.py; items, order, seeds, prompts, caps of arm P / K (bd40{a,b,c}K). Whole state charged (14,598,240 B). nb = blocks that fit with all 8 layers at 2 bit: every layer's final width is 2, so the sensitivities have nothing to choose; when no block fits any more the text ends (n_end), open = wrong
  go | smoke | check SPEC.. | end ARM | grade ARM  (aP8 bP8 cP8)"""
import json,sys,glob,os,inspect
import mk144 as Z
M,R,E,rd,PB,UB,WIN,blk=Z.M,Z.R,Z.E,Z.rd,Z.PB,Z.UB,Z.WIN,Z.blk;T1=32768;PQ={4:139264,3:106496,2:73728}
head=lambda *_:dict(plan='U8',cmp='U8h',mode='gen',pb=PB,ledger_state=UB,real=UB,kv2='signed',cvt='slope',driver='ref172')
def sim(p,end,nb): return {n:(w:=next((w for w in(4,3,2) if blk(n)*PQ[w]<=nb*PQ[2]),0),UB+WIN+T1+8*blk(n)*PQ[w] if w else None) for n in range(p+1,end+1)}
def row(x,a,nb,h):
    m=x['meta'];p=len(x['prompt_ids']);e=next((n for n in range(p+1,p+h+1) if blk(n)>nb),p+h+1)-1;assert e>p and blk(p)*PQ[4]<=nb*PQ[2];F=sim(p,e,nb);cap=m['M'];assert all(v[0] and v[1]<=cap for v in F.values()),x['rid']
    return dict(x,rid=f"{x['group']}_72{a}{x['rid'][-1]}",n_end=e-p,meta=dict(m,label='step172',arm='d72'+a,j='PMK',M=cap,last=e,pmk=dict(fin=[2]*8,nb=nb)))
def go():
    for c in 'abc':
        L=[];Q=[]
        for f in sorted(glob.glob(R+f'bd40{c}K_[0-9][0-9].json')):
            O=[row(x,c+'P8',(x['meta']['M']-UB-WIN-T1)//(8*PQ[2]),x['n_end']) for x in json.load(open(f))['rows']];L+=[o['n_end'] for o in O];Q+=[o['meta']['pmk']['nb'] for o in O];json.dump(dict(head(),rows=O),open(R+f'bd72{c}P8_{f[-7:-5]}.json','w'))
        print(c,len(L),'rows; tokens that can be written',min(L),'to',max(L),'; blocks',min(Q),max(Q),'; all layers go to 3 bit at',[128*(q*PQ[2]//PQ[4]+1)+128 for q in(min(Q),max(Q))],'to 2 bit at',[128*(q*PQ[2]//PQ[3]+1)+128 for q in(min(Q),max(Q))],'cached tokens')
def smoke():
    X=json.load(open(R+'bd40aK_00.json'))['rows'][:3];O=[]
    for i,x in enumerate(X): nb=8+2*i;x['meta']['M']=UB+WIN+T1+8*PQ[2]*nb+1000;O.append(row(x,'s'+'xyz'[i],nb,5120))
    json.dump(dict(head(),rows=O),open(R+'s172p.json','w'));print('smoke rows',[(o['n_end'],o['meta']['pmk']) for o in O])
def check(q,d):
    assert all(d.get(k)==v for k,v in head().items()) and q['rids'].tolist()==[x['rid'] for x in d['rows']];t=0
    for r,x in enumerate(d['rows']):
        p=len(x['prompt_ids']);la=int(q['last'][r]);F=sim(p,la,x['meta']['pmk']['nb']);assert la>p
        for n,(w,b) in F.items(): assert w and q['ledger'][r,n]==b<=x['meta']['M'] and q['pw'][r,n].tolist()==[w]*8,(x['rid'],n,int(q['ledger'][r,n]),b,q['pw'][r,n].tolist(),w);t+=1
    return t
s0="s=open(os.path.join(HERE,f)).read()"
if __name__=='__main__':
    w,*v=sys.argv[1:]
    if w in('go','smoke'): globals()[w](*v);sys.exit()
    if w=='check':
        import numpy as np;bad=0
        for n in v:
            try: print(n,'widths of every layer and bytes = the formula at every token, 8-bit state charged, never over the cap PASS',check(dict(np.load(E+n[n[0]=='b':]+'.jsonl.j107.npz').items()),rd(n)))
            except (AssertionError,FileNotFoundError) as e: print(n,'FAIL',e);bad=1
        sys.exit(bad)
    Z.check=Z.M.check=check;s=inspect.getsource(getattr(Z,w)).replace('d44','d72').replace('mk144.py','mk172.py').replace('run144.sh','run172.sh')
    if w=='grade':
        assert s.count(s0)==1;s=s.replace(s0,s0+";k=\"len(r[g]['gen'])==L)\";assert s.count(k)==1;s=s.replace(k,\"len(r[g]['gen'])==X[g]['n_end'])\")")
    ns=dict(vars(Z));ns.update(head=head,check=check);exec(s,ns);ns[w](*v)
