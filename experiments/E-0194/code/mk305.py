"""mk305.py [d] (host): STEP 305 b, long output that is NOT maths (user 12-30 16:5x), beside the main tasks (305 a): 720 interleaved counters as step 304, 100 NEW texts (seed 305), one sample, cap .50, with a TRUE ceiling
 UL  uncompressed (W4 weights, BF16 state and KV, vLLM, Slurm)     ZL  8-bit state under FILL, KV 4, nothing lowered     XM  X (encode at every write)     GL  the candidate: fill + X's rule with the prices taken under fill, cap minus 3,840 B
FROZEN before any output (round i14). Right = whole line, of 720; paired by text; bootstrap 95 %:
 SETTING  usable when UL ends >= 90 % and UL - XM (all lines) >= +5.0; else what follows is told beside only
 GAIN     GL - XM >= +3.0 with the interval above 0: the write rule + its prices give answers in long output beyond maths
 CAUSE    texts that leave the asked form (brk304's test): ZL and UL <= 15 of 100 and XM >= 50: encoding at every write breaks the form, not the task and not the cuts
Forecast (lead): UL 54 % right, XM 47, GL 51; break UL 8, ZL 8, XM 80, GL 8
STEP 305 a, main tasks, 200 items x 2 seeds, whole answer right, X on file, maths and puzzles told apart, tasks resampled by item:
 PRIMARY  G - X at N8 .50 (q179b50PX): >= +3.0 with the interval above 0 = the candidate replaces X; upper end < 3.0 at .50 AND .60 = the codec line gives no answers on the main tasks. Between: N16 .50 decides
 SPLIT    F - X and G - F at N8 .50 (q179b50FX): told, no bar. N8 .60 (q179b60PX): told, same bar
Limits: the engine still holds the old queue beside the new one, so no equal measured peak yet; rivals under fill are owed before any credit to the choice"""
import json,os,sys,numpy as np,mk304 as A,mk268 as M,sched179 as S,mk179 as K9,mk300f as F
from verify179 import walk
SP=A.SP;src=A.src;ns={};exec(compile(src[src.index('def gen(i):'):src.index('def prompt(')].replace(A.a,'np.random.default_rng([305,i])'),'gen305','exec'),dict(np=np,N=720,K=M.K),ns);gen=ns['gen']
def main():
    import tokenizers;tok=tokenizers.Tokenizer.from_file(M.D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');I=[gen(i) for i in range(M.NI)];T=lambda t:tok.encode(t,add_special_tokens=False).ids
    assert all(gen(i)!=A.gen(i) for i in range(5));ids=[T('<|im_start|>user\n'+M.prompt(*x)+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n') for x in I];G=[len(T(M.gold(*x))) for x in I];print('prompt',min(map(len,ids)),max(map(len,ids)),'gold',min(G),max(G))
    st,kv,_=F.old_prices();m=S.menu(A.H+'/cells_all.npz',[]);J=lambda t:json.loads(json.dumps(t));NE=14336;Z=json.load(open(SP+'q179t68Xz.json'));X=json.load(open(SP+'q179t69XH.json'));memo={};out=dict(UL=[],ZL=[],XM=[])
    for i in range(M.NI):
        p=len(ids[i]);full=K9.UB+K9.WIN+((p+max(G))//128)*K9.kvb(1,[4]*64);c=int(.5*full)
        if (p,c) not in memo: e,end=S.solve('Q',c,p,NE,st,kv,m,0);t=J(S.table(e,'Q'));y=walk(J(t),p,p+NE,c,every=False);memo[p,c]=t
        for a,D in(('UL',Z),('ZL',Z),('XM',X)):
            r=J(D['rows'][i]);r.update(prompt_ids=ids[i],group=f'cnt_{i:03d}',rid=f'cnt_{i:03d}_79t69{a}',seed=3050000+i,n_end=NE);r['meta'].update(item=f'counters720b|{i}',idx=i,label='step305',arm='d79t69'+a,last=p+NE,len0=G[i])
            if a=='XM': r['meta'].update(M=c,tab=memo[p,c])
            if a=='ZL': r['meta'].update(wr='fill',phase='fold',tab=[[(p+NE-1)//128*128,{'l':[['K',0,0,3]]}]])  # one KV step at the very end of the budget (the engine wants a table), 2,000 tokens after the task ends
            out[a].append(r)
    w=lambda n,d:json.dump(d,open(SP+n+'.json','x'));h=lambda D,**k:dict({k_:v for k_,v in D.items() if k_!='rows'},**k)
    n,d=(None,None)
    w('q179t69UL',h(Z,rows=out['UL']));w('q179t69XM',h(X,rows=out['XM']));w('q179t69ZL',h(X,driver='joint300',k0=F.K0,rows=out['ZL']))
    n,d=F.make('q179t69XM','q179t69GL','79t69XM','79t69GL','../fill_price.npz','step305');w(n,d)
if __name__=='__main__': main()
