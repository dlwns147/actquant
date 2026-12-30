"""mk318c.py (host): step 318, NEW counters: 100 texts, seed 318, none of steps 304, 305 (mk305.py's text, changed by the script of 12-31 00:3x); .50 of each text's own full memory. q179kd1X (only the source of the caps, not run), q179kd1G, ucd318 (vLLM, uncompressed). Then mk317e.py f q179kd1G --legal -> q179kd1Q; mk318l.py -> q179kd1L after G has run"""
import json,os,sys,numpy as np,mk304 as A,mk268 as M,sched179 as S,mk179 as K9,mk300f as F
from verify179 import walk
SP=A.SP;src=A.src;ns={};exec(compile(src[src.index('def gen(i):'):src.index('def prompt(')].replace(A.a,'np.random.default_rng([318,i])'),'gen318','exec'),dict(np=np,N=720,K=M.K),ns);gen=ns['gen']
def main():
    import tokenizers;tok=tokenizers.Tokenizer.from_file(M.D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');I=[gen(i) for i in range(M.NI)];T=lambda t:tok.encode(t,add_special_tokens=False).ids
    import mk305;seen={str(f(i)) for f in(A.gen,mk305.gen) for i in range(M.NI)};assert not any(str(x) in seen for x in I),'a text of step 304 or 305';ids=[T('<|im_start|>user\n'+M.prompt(*x)+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n') for x in I];G=[len(T(M.gold(*x))) for x in I];print('prompt',min(map(len,ids)),max(map(len,ids)),'gold',min(G),max(G))
    st,kv,_=F.old_prices();m=S.menu(A.H+'/cells_all.npz',[]);J=lambda t:json.loads(json.dumps(t));NE=14336;Z=json.load(open(SP+'q179t68Xz.json'));X=json.load(open(SP+'q179t69XH.json'));memo={};out=dict(XM=[])
    for i in range(M.NI):
        p=len(ids[i]);full=K9.UB+K9.WIN+((p+max(G))//128)*K9.kvb(1,[4]*64);c=int(.5*full)
        if (p,c) not in memo: e,end=S.solve('Q',c,p,NE,st,kv,m,0);t=J(S.table(e,'Q'));y=walk(J(t),p,p+NE,c,every=False);memo[p,c]=t
        for a,D in(('XM',X),):
            r=J(D['rows'][i]);r.update(prompt_ids=ids[i],group=f'cnt_{i:03d}',rid=f'cnt_{i:03d}_79kd1X',seed=3180000+i,n_end=NE);r['meta'].update(item=f'counters720c|{i}',idx=i,label='step318',arm='d79kd1X',last=p+NE,len0=G[i])
            if a=='XM': r['meta'].update(M=c,tab=memo[p,c])
            out[a].append(r)
    w=lambda n,d:json.dump(d,open(SP+n+'.json','x'));h=lambda D,**k:dict({k_:v for k_,v in D.items() if k_!='rows'},**k)
    w('q179kd1X',h(X,rows=out['XM']));json.dump(dict(rows=[dict(rid=r['rid'][:-6]+'U',prompt_ids=r['prompt_ids'],seed=r['seed'],max=NE) for r in out['XM']]),open(SP+'ucd318.json','x'))
    n,d=F.make('q179kd1X','q179kd1G','79kd1X','79kd1G','../fill_price.npz','step318');w(n,d)
if __name__=='__main__': main()
