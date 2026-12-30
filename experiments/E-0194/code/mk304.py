"""mk304.py [d] (host): STEP 304, does ANY better choice or write rule have room to show in ANSWERS? Longer interleaved counters (mk268's task, 720 lines, about 12,050 written tokens = class N8, seed 304, 100 new texts, one sample) at the settled cap .50 (of the memory with nothing lowered at the task's own length)
 XZ  nothing lowered (state 8 bit by X's rule, KV 4; over the cap; reference for the room)    XL  our method X    FL  X's queue with the FILL write rule (cap minus 3,840 B; made by mk300f.make after this file)
WHY (round i13, Codex, Claude, Gemini and the lead apart): on 420 lines the uncut row is only +2.6 lines a 100 above X within reach at .50 and +0.4 at .60, so no score or write rule can show there; fill's fresh errors fall in the last third (10.96 -> 6.85 a 100), where few lines are left to save
FROZEN before any output; right = the whole line equals the true line, of 720 required lines, paired by text, bootstrap 95 %:
 GATE  XZ ends by itself >= 90 % and is right >= 55 %; else the task is too long for the model and this setting is dropped
 ROOM  XZ - XL over the lines BOTH write >= 8.0 points: differences between scores can show here; 4 to 8: weak, told; < 4: X is at its ceiling here as well, no more score work on counters
 FILL  FL - XL right of all required lines >= +3.0 with the interval above 0: the write rule gives answers and joins the method for that; else it stays for time and KL only. Beside: fresh errors a 100 lines, last third, ends, tokens
Forecast (lead): gate passes at 60 to 65 % right; room +8 to +12; fill +3 (+1 to +5)"""
import json,os,sys,numpy as np,mk268 as M,sched179 as S,mk179 as K9
from verify179 import walk
import mk300f as F
DRY=len(sys.argv)>1;SP=K9.SP+'/';M.N=720;H=os.path.dirname(os.path.abspath(__file__))
src=open(os.path.join(H,'mk268.py')).read();a='np.random.default_rng([268,i])';assert src.count(a)==1
ns={};exec(compile(src[src.index('def gen(i):'):src.index('def prompt(')].replace(a,'np.random.default_rng([304,i])'),'gen304','exec'),dict(np=np,N=720,K=M.K),ns);gen=ns['gen']
def main():
    import tokenizers;tok=tokenizers.Tokenizer.from_file(M.D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');I=[gen(i) for i in range(M.NI)];T=lambda t:tok.encode(t,add_special_tokens=False).ids
    ids=[T('<|im_start|>user\n'+M.prompt(*x)+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n') for x in I];G=[len(T(M.gold(*x))) for x in I];print('prompt',min(map(len,ids)),max(map(len,ids)),'gold',min(G),max(G))
    st,kv,_=F.old_prices();m=S.menu(H+'/cells_all.npz',[]);J=lambda t:json.loads(json.dumps(t));NE=14336;Z=json.load(open(SP+'q179t68Xz.json'));X=json.load(open(SP+'q179t69XH.json'));memo={};out={'XZ':[],'XL':[]};held=set()
    for i in range(M.NI):
        p=len(ids[i]);full=K9.UB+K9.WIN+((p+max(G))//128)*K9.kvb(1,[4]*64);c=int(.5*full)
        if (p,c) not in memo: e,end=S.solve('Q',c,p,NE,st,kv,m,0);t=J(S.table(e,'Q'));y=walk(J(t),p,p+NE,c,every=False);memo[p,c]=t,max(y)-p
        t,h=memo[p,c];held.add(h)
        for a,D in(('XZ',Z),('XL',X)):
            r=J(D['rows'][i]);r.update(prompt_ids=ids[i],group=f'cnt_{i:03d}',rid=f'cnt_{i:03d}_79t69{a}',seed=3040000+i,n_end=NE);r['meta'].update(item=f'counters720|{i}',idx=i,label='step304',arm='d79t69'+a,last=p+NE,len0=G[i])
            if a=='XL': r['meta'].update(M=c,tab=t)
            out[a].append(r)
    print('X holds',sorted(held),'new tokens; tables',len(memo),'cap MB',round(c/1e6,1))
    if not DRY:
        for a,D in(('XZ',Z),('XL',X)): json.dump(dict({k:v for k,v in D.items() if k!='rows'},rows=out[a]),open(SP+f'q179t69{a}.json','x'))
        n,d=F.make('q179t69XL','q179t69FL','79t69XL','79t69FL',None,'step304');json.dump(d,open(SP+n+'.json','x'))
if __name__=='__main__': main()
