"""mk399.py [write] (host): step 399 (review 0101-0945: B1 on Qwen, and D3). Counters, 100 texts, same prompts and seeds, driver joint371 (plain state code, PW, every write), one KV code
On (kr1) = Oa's own ordered list of 128 one-width KV steps, in two lots of 64 at Od's two tokens. State as Oa and Od. Oa - Od (step 393, +2.52) mixed WHEN with WHICH units and how deep; now Oa - On = when alone, On - Od = which and how deep
WHERE THE LOSS OF THE METHOD LIES (uncompressed 53.9; Og 45.6 at .50, 47.0 at .60). Ideal replacements, ABOVE the cap on purpose, no rivals, no method:
Ok (kr1, kr6) = Og with the state kept at 8 bit, KV steps as Og       Ot (kr1, kr6) = Og's state steps, KV kept at 4 bit       Oz (kr6 only) = neither lowered
 each ends at Og's own last token (Oz is cut there by the reader, both caps). In Ok and Oz ONE head of 768, the first that Og takes to 2 bit, goes to 2 bit at Og's first step: the launcher's checks want a low store at work
FROZEN 2027-01-01 09:57 before output; right % of 720 lines, texts resampled, 95 %, bar 1.9 lines with the interval above 0, lines both wrote beside it:
 WHEN: Oa - On; WHICH: On - Od. The words 'one unit at a time' are kept only if WHEN passes; if only WHICH passes: the order and depth of the steps earned step 393, not the delay
 STATE: Ok - Og; KV: Ot - Og, at each cap. STATE passes at either cap = contribution 2 is opened again on content: next the same widths written once in 9 (its cost in endings told beside). STATE upper end < 1.9 at both = no state code or state price can show content here: closed on Qwen. KV passes = what is left sits in the 2 and 3 bit KV code; sizes go to the user. Neither though Oz - Og passes = the two damages overlap, told so
 ADDED 2027-01-01 10:05, before output, from round i32 (Codex, Claude, Gemini all expect the STATE CODED AT EVERY WRITE, from the 8-bit start on, to cost most of it): START: uncompressed - Oz >= 1.9 above 0 = then Z9 (Oz coded once in 9 writes, the same constants, a driver of its own) and Oz with KV exact are run to say which. STEPS: Oz - Og, upper end < 1.9 at a cap = no choice of cuts can show content on this task there
Forecast (lead): WHEN +1.5, WHICH +1; STATE +1.5 / +1, KV +5 / +4"""
import json,sys,numpy as np,mk179 as K9,mk386 as X,sched179 as S,verify179 as V
rd=lambda a:json.load(open(f'{K9.SP}/q179{a}.json'));W=lambda t,p,L,M:V.walk(t,p,p+L,M,False,False);big=1<<28
def steps(tab):
    """KV steps of a table in order; a unit down two widths at one token = two steps, the deeper after all others of that token"""
    u=[4]*64;o=[]
    for n,e in tab:
        a=[]
        for R,l,h,w in e.get('l',[]): i=K9.num(R,l,h);a+=[(u[i]-v,n,i,v) for v in range(u[i]-1,w-1,-1)];u[i]=w
        o+=[x[1:] for x in sorted(a,key=lambda x:x[0])]
    return o
def out(cell,a,src,fn,by):
    D=rd(cell+src);memo={}
    for i,y in enumerate(D['rows']):
        m=y['meta'];p,L=len(y['prompt_ids']),y['n_end'];k=(p,L,m['M'])
        if k not in memo: memo[k]=fn(i,m['tab'],p,L,m['M'])
        assert y['rid'].count('79'+cell+src)==1;y['rid']=y['rid'].replace('79'+cell+src,'79'+cell+a);t,M=memo[k];m.update(tab=t,M=M,arm='d79'+cell+a,label='step399',by=by)
    if 'write' in sys.argv: json.dump(D,open(f'{K9.SP}/q179{cell}{a}.json','x'))
    for (p,L,_),(t,M) in memo.items(): w=W(t,p,L,M);e=max(w);print(cell,a,len(D['rows']),'rows; reach',e-p,'end widths KV 4/3/2',w[e][2],'state bytes at the end %.2f MB'%(w[e][1]/2**20),'M %.1f MB'%(M/2**20),'entries',len(t))
OD=rd('kr1Od')['rows']
def grouped(i,tab,p,L,M):
    od=OD[i]['meta']['tab'];nk=[n for n,e in od if 'l' in e];s=steps(tab);assert len(nk)==2 and len(s)==128 and len(OD[i]['prompt_ids'])==p
    E=[(n,'s',h,int(w)) for n,e in tab for w,g in e.get('m',[]) for h in g]+[(nk[j//64],'k',u,w) for j,(_,u,w) in enumerate(s)];t=X.J(S.table(E,'Q'));a,b=W(t,p,L,M),W(od,p,L,M);assert max(a)==max(b) and all(a[n][1]==b[n][1] for n in b),('reach or state bytes',max(a)-p,max(b)-p)
    print('On: V steps in the first lot',sum(u>31 for _,u,_ in s[:64]),', at 2 bit after it',sum(w==2 for *_,w in s[:64]));return t,M
def ideal(kind):
    def f(i,tab,p,L,M):
        h0=next(h for n,e in tab for w,g in e.get('m',[]) if w==2 for h in g);n0=next(n for n,e in tab if 'm' in e);r=max(W(tab,p,L,M));E=[]
        for n,e in tab:
            if 's' in kind: E+=[(n,'s',h,int(w)) for w,g in e.get('m',[]) for h in g]
            if 'k' in kind: E+=[(n,'k',K9.num(R,l,h),w) for R,l,h,w in e.get('l',[])]
        if 's' not in kind: E.append((n0,'s',h0,2))
        t=X.J(S.table(sorted(E,key=lambda e:e[0]),'Q'))
        if kind=='': return t,big
        a=W(t,p,L,big);M=max(b for n,(b,*_) in a.items() if n<=r);assert max(W(t,p,L,M))==r,('does not end with Og',max(W(t,p,L,M))-p,r-p);return t,M
    return f
out('kr1','On','Oa',grouped,"step 399: Oa's KV steps in two lots at H's tokens")
for c in('kr1','kr6'): out(c,'Ok','Og',ideal('k'),'step 399: Og, state kept at 8 bit, above the cap');out(c,'Ot','Og',ideal('s'),'step 399: Og, KV kept at 4 bit, above the cap')
out('kr6','Oz','Og',ideal(''),'step 399: nothing lowered, above the cap')
