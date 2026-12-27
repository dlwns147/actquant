"""mk165.py (host or container; python3): step 150a, ceiling arm JC on N16 (copy of mk165.py for class c) = arm K (HKs: KV 4 > 3 > 2 bit, oldest first, lowered at the token K lowers) with the state at U8 + U8h from the first token to the last. Driver ref144.py, not edited (its text = arm K's driver joint140h.py + the state plan's size + the prompt scale; smoke s144r)
  OVER THE CAP, a ceiling and no arm of the table: the ledger charges HX1017's 6,997,856 B, the state takes 14,598,240 B. spec 'over' = 7,600,384 B
  go         bd40cK_KK -> bd50cJC_KK: K's items, order, seeds, limits; only the state plan, constants and names differ
  check SPEC..   OUT.j107.npz against the formulas at every token (charged bytes <= limit, blocks at 4 / 3 / 2 bit), then widths and charged bytes = K's as run at every common token (a text of K not on file = FAIL), then real bytes = charged + 7,600,384 at every token -> OUT.real.npz {rids, real [row, cached tokens], M, over}
  end | end1 | grade | grade1 ARM (bJC)   as mk144.py -> e35_d50cJC(1), results/pu_d50cJC(1)_{math,zebra}.jsonl. Prints no score"""
import json,os,sys,glob,inspect
import mk144 as Z
K,M,R,E,rd,PB,UB=Z.K,Z.M,Z.R,Z.E,Z.rd,Z.PB,Z.UB;OVER=UB-PB;NAME=['']
assert UB==768*(8*2048+512)+8*264*768+96 and OVER==7600384      # 768 heads at 8 bit + the queue of 8 writes: the driver's own count of the layout
head=lambda *_:dict(plan='U8',cmp='U8h',mode='gen',pb=PB,real=UB,over=OVER,kv2='signed',cvt='slope')
def go():
    N=0
    for f in sorted(glob.glob(R+'bd40cK_[0-9][0-9].json')):
        d=json.load(open(f));k=f[-7:-5];O=[]
        assert {q:v for q,v in d.items() if q!='rows'}==dict(plan='HX1017',cmp='HX1017_u2',mode='gen',pb=PB,kv2='signed',cvt='slope')
        for x in d['rows']: assert x['rid'][:-1]==f"{x['group']}_40cK" and x['meta']['j']=='HKs' and not x['hist'];O.append(dict(x,rid=f"{x['group']}_50cJC{x['rid'][-1]}",meta=dict(x['meta'],label='step150a',arm='d50cJC')))
        J=rd(f'bd44cJK_{k}')['rows'];assert [(x['group'],x['rid'][-1],x['seed'],x['prompt_ids'],x['n_end'],x['meta']['M']) for x in J]==[(x['group'],x['rid'][-1],x['seed'],x['prompt_ids'],x['n_end'],x['meta']['M']) for x in O],k
        json.dump(dict(head(),rows=O),open(R+f'bd50cJC_{k}.json','w'));N+=len(O)
    assert N==400;print('bd50cJC_00..15',N,'rows: items, order, seeds, prompts, limits = K and = JK; state',UB,'B, charged',PB,'B, over the cap by up to',OVER)
def check(q,d):
    import numpy as np
    assert all(d.get(k)==v for k,v in head().items()) and all(x['meta']['j']=='HKs' and x['meta']['arm']=='d50cJC' for x in d['rows']),'not a spec of arm JC'
    t=Z0(q,d);assert q['rids'].tolist()==[x['rid'] for x in d['rows']];H={};n=low=0
    for f in sorted(glob.glob(E+'d40cK_[0-9][0-9].jsonl.j107.npz')): z=dict(np.load(f).items());H.update({g.replace('_40cK','_'):(z,i) for i,g in enumerate(z['rids'].tolist())})
    for r,x in enumerate(d['rows']):
        g=f"{x['group']}_{x['rid'].rstrip('e')[-1]}";assert g in H,(x['rid'],'arm K as run is not on file here');z,i=H[g];p=len(x['prompt_ids']);s=slice(p+1,min(int(q['last'][r]),int(z['last'][i]))+1)
        assert z['plen'][i]==p==q['plen'][r] and z['M'][i]==x['meta']['M']==q['M'][r] and s.stop>s.start,(x['rid'],'prompt or limit differs from K')
        assert (q['pw'][r,s]==z['pw'][i,s]).all() and (q['ledger'][r,s]==z['ledger'][i,s]).all(),(x['rid'],'KV widths or charged bytes differ from K as run');n+=s.stop-s.start;low+=int((q['pw'][r,s,1:3].sum(1)>0).sum())
    real=np.where(q['ledger']>0,q['ledger']+OVER,0);pw=q['pw'].astype(np.int64);ex=0
    for r,x in enumerate(d['rows']):      # real bytes counted anew from the widths and the state's layout
        s=slice(len(x['prompt_ids'])+1,int(q['last'][r])+1);y=UB+Z.WIN+pw[r,s,0]*Z.b8+pw[r,s,1]*Z.b4+pw[r,s,2]*Z.b2;assert (y==real[r,s]).all() and (y-OVER<=x['meta']['M']).all(),(x['rid'],'excess is not',OVER);ex=max(ex,int((y-x['meta']['M']).max()))
    assert ex<=OVER
    if NAME[0]: np.savez_compressed(E+NAME[0]+'.jsonl.real.npz',rids=q['rids'],real=real,M=q['M'],over=OVER)
    print(f'   against K as it ran: {len(d["rows"])} of {len(d["rows"])} rows, KV widths and charged bytes equal at all {n} common tokens ({low} of them with lowered blocks); real bytes = charged + {OVER} at every token, at most {ex} B over the limit');return t
Z0=Z.check;Z.check=M.check=check
def old(f):
    s=inspect.getsource(getattr(Z,f)).replace('d44','d50').replace('mk144.py','mk165.py').replace('run144.sh','run165.sh');assert s.count('d50')>=2;ns=dict(vars(Z));ns['head']=head;exec(s,ns);return ns[f]
if __name__=='__main__':
    w,*v=sys.argv[1:]
    if w=='check':
        import numpy as np;bad=0
        for n in v:
            NAME[0]=n[1:] if n[0]=='b' else n
            try: k=check(dict(np.load(E+NAME[0]+'.jsonl.j107.npz').items()),rd(n));print(n,f'KV widths and charged bytes equal the formula at every token ({k}), charged bytes never over the limit PASS')
            except (AssertionError,FileNotFoundError) as e: print(n,'FAIL',e);bad=1
        sys.exit(bad)
    if w=='go': go();sys.exit()
    assert v==['cJC'],v;old(w.rstrip('1'))(*v,w[-1]=='1')
