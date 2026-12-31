"""mk377.py [dry] (host, CPU, seconds): specs of step 377 for hy377.py; dry = print, write nothing. Never replaces a file
QUESTION which 2-bit code of the state should stand in our method's own cuts: step 373 held the whole state at one width, where nearest beat the quad dither and read-shaped rounding (RSR) helped at 3, 6, 8 bit
RULE, FROZEN before any output (read377.py prints it): a 2-bit code replaces the dither in arm X if its KL / O's (rule 1) is <= .90 with the simultaneous interval below 1 on the 8 verdict texts, and the direction holds on the 8 others; else X stays as it is. Rule 9 is told beside. KL only, no answers.
       candidates = the arms that differ from O at 2 bit only: D (dither, no RSR), N (nearest), R (RSR, no dither). P and Q also round 8 6 4 3 bit otherwise: told, cannot replace. Simultaneous = over all rule-1 arms of the table '/ O/1' (P Q D N R X). O, not X, is the yardstick as the rule says; the same against X beside it
TEXTS  rq377_0 .. 7 = the texts of rq373_0 .. 7 (verdict), rq377_8 .. 15 = the others; each the W4 model's own uncompressed output (mk373.py)
CUTS   arm X's own planner, not a copy: sched179.solve('Q', ..) as in the specs q179r50X* (prices p164h + p179h_k1 signed, sha faa03ceb927642cb, menu cells_all.npz, no width dropped, cap ratio .50), called for each text with ITS prompt length and target length T; state and KV cuts are planned together, 'tab' keeps both, 'cuts' only the state's
       held here first: the same call with T = 5,120 gives back the tables on file of q179r50X0, all prompt lengths
       cap M = sched179.cap: .5 (4-bit KV of T tokens + 8-bit state + window) + the prompt's blocks at 2 bit. At .50 not even everything at 2 bit fits the last blocks: as in arm X's own rows the text ENDS where the memory is full (about 2,650 of 3,072 tokens, 7,500 of 8,192). The replay stops there: gen is cut at the last token the engine would write
       with T = 3,072 and a prompt over some 400 tokens the first cuts stand at the prompt's end already
ARMS   16 rows: exact; P Q D N R O X U and N+ (duplicate of N, batch check) under rule 1; P Q D N R O under rule 9. Letters: hy377.py. X has arm X's constants U8z .. U2z; U = state 8 bit nearest, never cut
ALSO   rq377s = smoke: the longest prompt of the second half, 300 tokens, the text's cuts moved to n' = p + (n - p) 290 // reach, so all widths are entered
       rq377L_0 .. 7: T = 8,192, two texts of each kind whose uncompressed output has at least 8,192 tokens, in the order of rq373_0 .. 15"""
import json,os,sys;sys.dont_write_bytecode=True
import numpy as np
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,HERE);import sched179 as S9
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';S=D+'E-0191/specs/';A=['exact']+[c+'/1' for c in 'PQDNROXU']+['N/1+']+[c+'/9' for c in 'PQDNRO'];R_=.5;assert len(A)==16
RULE='a 2-bit code replaces the dither in arm X if its KL / O\'s (rule 1) is <= .90 with the simultaneous interval below 1 on the 8 verdict texts, and the direction holds on the 8 others; else X stays as it is. Rule 9 is told beside. KL only, no answers.'
def planner():
    x,src=S9.load(S9.O+'p179h_k1');assert src['sha']=='faa03ceb927642cb' and src['kvsign']==1,src;st,kv=S9.prices(x,np.arange(32));m=S9.menu(os.path.join(HERE,'cells_all.npz'),[])
    def plan(p,T):
        S9.LIM['T377']=T;M=S9.cap(R_,'T377',p);E,e=S9.solve('Q',M,p,T,st,kv,m,S9.PB);t=json.loads(json.dumps(S9.table(E,'Q')));g=S9.walk(t,p,p+T,M,every=False);assert max(g)<=e and max(v[0] for v in g.values())<=M;return t,M,e
    return plan
def check(plan):
    J=json.load(open(S+'q179r50X0.json'));assert (J['cells'],J['drop'],J['kvsign'],J['driver'])==('cells_all.npz',[],1,'joint187');P={len(r['prompt_ids']):r['meta'] for r in J['rows']}
    for p,m in P.items(): t,M,_=plan(p,5120);assert t==m['tab'] and M==m['M'],('the planner does not give the table on file',p)
    print('planner: tables and caps of q179r50X0 given back for all',len(P),'prompt lengths')
state=lambda tab:[[n,e['m']] for n,e in tab if e.get('m')]
def spec(o,x,plan,T):
    p=len(x['prompt_ids']);tab,M,e=plan(p,T);N=min(T,e-p+1);assert len(x['gen'])>=N;c=state(tab);s=np.full(768,8);tr=[]
    for n,ev in c:
        for w,h in ev: assert (s[h]>w).all();s[h]=w
        tr.append((n-p,round(float(s.mean()),2)))
    return dict(model=o['model'],T=T,cls=o['cls'],half=o['half'],arms=A,rule=RULE,rows=[dict(rid=x['rid'],prompt_ids=x['prompt_ids'],gen=x['gen'][:N],full=x['full'],seed=x['seed'],cuts=c,tab=tab,M=M,r=R_,last=e)]),tr
def full(rid):
    """the whole uncompressed output of a text of rq373"""
    L=lambda f:(json.loads(l) for l in open(D+f))
    if rid.startswith('math|'): return next(r['gen'] for r in L('E-0191/out/f/ref_w4_0.jsonl') if 'math|'+r['meta']['item']==rid)
    if rid.startswith('cnt_'): return next(r['gen'] for r in L('E-0194/b/ucd318.jsonl') if r['rid']==rid)
    return next(r['gen'] for r in L('E-0194/b/ref306_U.jsonl') if r['id']==rid)
def main():
    plan=planner();check(plan);O={};J=[json.load(open(S+f'rq373_{i}.json')) for i in range(16)]
    def put(n,o,tr): O[n]=o;x=o['rows'][0];print(n,o['half'],o['cls'],x['rid'],'prompt',len(x['prompt_ids']),'tokens',len(x['gen']),'| cap',x['M'],'| state cuts at',len(tr),'tokens; new tokens, mean width after:',tr[0],tr[len(tr)//4],tr[len(tr)//2],tr[-1],'| widths',sorted({w for _,e in x['cuts'] for w,_ in e},reverse=True))
    for i,o in enumerate(J): put(f'rq377_{i}',*spec(o,o['rows'][0],plan,3072))
    j=max(range(8,16),key=lambda i:len(J[i]['rows'][0]['prompt_ids']));o=json.loads(json.dumps(O[f'rq377_{j}']));x=o['rows'][0];p=len(x['prompt_ids']);q={}
    for n,e in x['cuts']:
        z=q.setdefault(p+(n-p)*290//(x['last']-p),{})
        for w,h in e: z.update({a:w for a in h})
    x['cuts']=[[n,[[w,sorted(a for a,v in z.items() if v==w)] for w in sorted(set(z.values()),reverse=True)]] for n,z in sorted(q.items())];x['gen']=x['gen'][:300];o['T']=300;s=np.full(768,8);tr=[]
    for n,e in x['cuts']:
        for w,h in e: assert (s[h]>w).all();s[h]=w
        tr.append((n-p,round(float(s.mean()),2)))
    assert {w for _,e in x['cuts'] for w,_ in e}=={6,4,3,2};put('rq377s',o,tr);k=0;n={}
    for i in range(16):
        o=J[i];x=o['rows'][0];c=o['cls']
        if x['full']<8192 or n.get(c,0)==2: continue
        g=full(x['rid']);assert len(g)==x['full'] and g[:3072]==x['gen'],x['rid'];n[c]=n.get(c,0)+1;put(f'rq377L_{k}',*spec(o,dict(x,gen=g),plan,8192));k+=1
    assert k==8 and len(n)==4,n
    if 'dry' not in sys.argv:
        for a,o in O.items(): json.dump(o,open(S+a+'.json','x'))
    print(('would write' if 'dry' in sys.argv else 'written'),len(O),'specs')
if __name__=='__main__': main()
