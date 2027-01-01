"""mk426z.py [--write] (host; step 426 z, decision i47, Claude's request): nothing lowered (Oz, above the cap) at the SAME 16K deadlines as q179v50{Og,Op}{0,1}f.json (mk426v.py), own text, own draw. An item stays only if BOTH Oz draws are still thinking at its L; the others are counted and told.
Reading (written before output): Oz - Og in right, paired on the items kept, pooled with 8K (+3.5 [-2.5, 9.5]), items resampled inside length, 95 %: upper end < 3 = no content left for any score at .50 here; >= 3 with the interval above 0 = late content loss, which memory loses it is the next test; else OPEN, told as open. Limits: items where the uncut plan ends before L are left out, which favours the method; expected half width about 4.5 points, so OPEN is the likeliest end."""
import json,sys,mkfa320 as F
import mk426 as M
if __name__=='__main__':
    T=F.tok();L={(r['meta']['item'],r['meta']['task']):r['meta']['fa'] for r in json.load(open(F.SP+'q179v50Og0f.json'))['rows']};A={}
    for s in '01':
        d=json.load(open(f'{F.SP}q179v50Oz{s}.json'));G={q['rid']:q for q in F.lines(f'{F.B}q179v50Oz{s}.jsonl')};A[s]=({k:v for k,v in d.items() if k!='rows'},{(r['meta']['item'],r['meta']['task']):(r,G[r['rid']]['gen']) for r in d['rows']})
    keep=[i for i in L if all(len(A[s][1][i][1])>=L[i] and F.TE not in A[s][1][i][1][:L[i]] for s in '01')];print('items',len(L),'kept',len(keep),{t:sum(i[1]==t for i in keep) for t in('math','zebra')})
    for s,(H,o) in A.items():
        R=[]
        for i in keep:
            r,g=o[i];p=len(r['prompt_ids']);pre=g[:L[i]];h=pre+F.close_ids(T,pre,'plain');n=len(h)+M.RES
            R.append(dict(r,rid=r['rid']+'_f426',hist=h,t_b=len(h),n_end=n,seed=r['seed']+7919,meta=dict(r['meta'],len0=n,last=p+n,fa=L[i],label='step426z')))
        if '--write' in sys.argv:
            f=f'{F.SP}q179v50Oz{s}f.json'
            with open(f,'x') as q: json.dump(dict(H,rows=R),q)
            print('written',f,len(R),H['driver'])
