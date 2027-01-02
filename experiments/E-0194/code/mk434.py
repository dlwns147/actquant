"""mk434.py [write] (host; step 434, review 0102-1500 D1): THE MISSING CELL of KV x state on KOR logic .50
              KV cut as the method    KV never cut (4 bit)
 state falls  Og (step 409)           Ot (THIS STEP)
 state 8 bit  Ok (step 432)           Oz (step 409)
 kp4Ot kp8Ot kp6Ot  Og's state cuts at Og's tokens, KV kept at 4 bit, ended at Og's own last token, above the cap by ledger. Diagnostic, never performance. Same program (joint371, k399.sh), 60 slots, prompts, seeds, both draws. DIFFERS from Og: KV widths after the first KV cut, nothing else
Reading frozen in read434.py"""
import json,sys,mk179 as K9,mk386 as X,sched179 as S,verify179 as V
big=1<<28;W=lambda t,p,L,M:V.walk(t,p,p+L,M,False,False)
for t_ in '486':
    D=json.load(open(f'{K9.SP}/q179kp{t_}Og.json'));memo={};cut=0;WL=json.load(open(f'wall409_kp{t_}.json'))
    for y in D['rows']:
        m=y['meta'];p,L=len(y['prompt_ids']),y['n_end'];k=(p,L,m['M'],json.dumps(m['tab']))
        if k not in memo:
            f=W(m['tab'],p,L,m['M']);r=max(f);assert r-p==WL[str(p)];t=X.J(S.table([(n,'s',h,int(w)) for n,e in m['tab'] for w,g in e.get('m',[]) for h in g],'Q'));a=W(t,p,L,big);assert all(a[n][1]==f[n][1] and a[n][2]==[64,0,0] for n in f),'state bytes differ from Og or KV is cut'
            M=max(b for n,(b,*_) in a.items() if n<=r);memo[k]=t,M,r,max(W(t,p,L,M)),next(n for n,e in m['tab'] if 'l' in e)
        t,M,r,q,_=memo[k];assert y['rid'].count('79kp%sOg'%t_)==1;y['rid']=y['rid'].replace('79kp%sOg'%t_,'79kp%sOt'%t_);m.update(tab=t,M=M,arm=f'd79kp{t_}Ot',label='step434',by='step 434: Og, KV kept at 4 bit, same state cuts and last token, above the cap')
        if q!=r: y['n_end']=r-p+128;m['last']=p+y['n_end'];cut+=1
    print(f'kp{t_}Ot',len(D['rows']),'rows | wall',min(v[2]-k[0] for k,v in memo.items()),max(v[2]-k[0] for k,v in memo.items()),'| M to %.1f MB'%(max(v[1] for v in memo.values())/2**20),'| n_end set in',cut,'| first KV cut of Og at',sorted({v[4] for v in memo.values()})[:3])
    if 'write' in sys.argv: json.dump(D,open(f'{K9.SP}/q179kp{t_}Ot.json','x'))
