"""mk168.py (host or container; python3): arm K8 = state fixed at 8 bit + PW (U8 + U8h) for ever, KV 4 > 3 > 2 oldest first, UNDER the cap (user 12-27 21:0x: 'state 8로 고정하고 kv 4 3 2로'). = arm JC (mk165.py, driver ref144.py, not edited) with the whole state charged: limit handed to the driver M - 7,600,384 with its 6,997,856 B for the state = limit M with 14,598,240 B.
  The KV then goes down earlier than K's, and once all KV is at 2 bit the next block does not fit: the text ends there, open texts count as wrong. n_end = that token
  go         bd40{a,b,c}K_KK -> bd68{a,b,c}K8_KK: K's items, order, seeds, prompts
  check SPEC..   formula at every token (mk144.check), then real bytes = charged + 7,600,384 <= the class's limit
  grade ARM (aK8 bK8 cK8)   as mk165.py"""
import json,sys,glob,inspect
import mk144 as Z
M,R,E,rd,PB,UB,Y=Z.M,Z.R,Z.E,Z.rd,Z.PB,Z.UB,Z.Y;OVER=UB-PB;assert OVER==7600384
head=lambda *_:dict(plan='U8',cmp='U8h',mode='gen',pb=PB,real=UB,over=OVER,kv2='signed',cvt='slope')
def go():
    for c in 'abc':
        L=[];Q=[]
        for f in sorted(glob.glob(R+f'bd40{c}K_[0-9][0-9].json')):
            O=[]
            for x in json.load(open(f))['rows']:
                m=x['meta'];p=len(x['prompt_ids']);assert m['j']=='HKs' and not x['hist'] and m['last']==p+x['n_end'];q=m['M']-OVER;F=Y.simH('H',p,m['last'],q);e=next((n for n,v in F.items() if v is None),m['last']+1)-1;assert e>p and all(F[n] is not None and F[n][1]<=q for n in range(p+1,e+1));L.append(e-p);Q.append(x['n_end'])
                O.append(dict(x,rid=f"{x['group']}_68{c}K8{x['rid'][-1]}",n_end=e-p,meta=dict(m,label='step168',arm=f'd68{c}K8',M=q,M_real=m['M'],last=e)))
            json.dump(dict(head(),rows=O),open(R+f'bd68{c}K8_{f[-7:-5]}.json','w'))
        print(c,len(L),'rows; tokens that can be written',min(L),'to',max(L),'of',min(Q),'to',max(Q))
def check(q,d):
    assert all(d.get(k)==v for k,v in head().items()) and all(x['meta']['j']=='HKs' and 'K8' in x['meta']['arm'] for x in d['rows']);t=Z0(q,d);assert q['rids'].tolist()==[x['rid'] for x in d['rows']]
    for r,x in enumerate(d['rows']): s=slice(len(x['prompt_ids'])+1,int(q['last'][r])+1);assert (q['ledger'][r,s]+OVER<=x['meta']['M_real']).all() and x['meta']['M']+OVER==x['meta']['M_real']
    return t
Z0=Z.check
def old(f):
    s=inspect.getsource(getattr(Z,f)).replace('d44','d68').replace('mk144.py','mk168.py').replace('run144.sh','run168.sh');assert s.count('d68')>=2;ns=dict(vars(Z));ns.update(head=head,check=check);exec(s,ns);return ns[f]
if __name__=='__main__':
    w,*v=sys.argv[1:]
    if w=='go': go();sys.exit()
    if w=='check':
        import numpy as np;bad=0
        for n in v:
            try: k=check(dict(np.load(E+n[n[0]=='b':]+'.jsonl.j107.npz').items()),rd(n));print(n,f'KV widths and bytes equal the formula at every token ({k}), 8-bit state charged, never over the limit PASS')
            except (AssertionError,FileNotFoundError) as e: print(n,'FAIL',e);bad=1
        sys.exit(bad)
    Z.check=M.check=check;old(w.rstrip('1'))(*v,w[-1]=='1')
