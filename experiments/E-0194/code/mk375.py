"""mk375.py NAME [task=zebra|kor] [K=2] [dup=2] [parts=2] [items=0 (all)] [after=0] [given=0] [show] (host): step 375 (owed 33), Falcon-H1R-7B, .50, answers of the step 328 items FORKED from one shared text. Does the ORDER in which state heads are lowered change right answers? Specs E-0191/specs/an375_NAME_p.json, hy375.py. after = n: smoke, texts stop n tokens after the fork
PLANS  as mk374.py: SS = our queue on stochastic stored-path prices at T = 16,384 (KOR 8,192); DS = SS's bytes, KV cuts and width counts, heads handed out by OUR price, CS = the same by GGA's cost under stochastic rounding. Their KV cuts and reach are the same, so memory ends them at the same token
DESIGN one trunk an item to its first unlike state cut (puzzles: median token 5,894 = the FIRST state cut of all), K couples from there, tokens and rounding drawn from the same numbers in DS, CS and DS' (a second row of DS)
given=1: nothing is sampled; the text is the first RIGHT uncompressed answer of the item (gate322, gate335 1 to 3) that passes the fork within the reach; read: log p of its answer part (after </think>) and of all its tokens after the fork
POWER, from files on disk before any output (12-31, read375.py power): 91 of 109 puzzles alive at the fork; two answers both alive there disagree in 33 % (other trunks, so an upper bound for one trunk); standard error of DS - CS = sqrt(91 x .33 / K) / 109 = 5.0 / 3.6 / 2.5 / 1.8 points for K = 1 / 2 / 4 / 8. An observed 3 points leaves 0 outside the 95 % interval from K = 11 on; found with 80 % power from K = 22
 K = 2 can show: that the fork and the coupling hold (DS' = DS, for how long), how often answers from ONE trunk flip (it sets the K needed), when the plans part the texts, and only an effect above about 7 points (10 with 80 % power). It is NOT read as 'no effect'
FROZEN before any output:
 0 VALID  the log says CHECK PASS (nothing compressed = the model's own pass), and no DS' differs from DS before its fork + 1. Else nothing is read
 1 PRIMARY  right rate DS - CS, all items of the class, couples averaged within an item, items whose trunk ended first count as 0 difference; 95 % interval by bootstrap over ITEMS (20,000). Above 0 = the head order changes right answers in our favour; below 0 = against; holds 0 = NOT DECIDED, with the interval as the size excluded; no words like 'equal'
 2 BESIDE, no verdict: DS' - DS the same way (chance alone); ended %; right among ended; cut by full memory %; first unlike token of CS and of DS' against DS, counted from the fork; one-sided items; the same with (DS + DS') / 2 for DS; flip rate of one trunk and the K for 3 points that follows from it
 3 K is not raised after a look at DS - CS: only on the flip rate and hours, both told before
 given=1: mean over items of [log p DS - log p CS] of the answer part, interval over items, beside DS' - DS. Bears on answers only if the answer part has room (mean log p of CS below -.05); told so
Right = benchmark's own grader (score169.py) and ended by the stop token, as in step 328."""
import sys,json,os,re,numpy as np
_a=[a for a in sys.argv[1:] if '=' not in a];_k=dict(task='zebra',K=2,dup=2,parts=2,items=0,after=0,given=0);_k.update({a.split('=')[0]:(a.split('=')[1] if a[:4]=='task' else int(a.split('=')[1])) for a in sys.argv[1:] if '=' in a});assert set(_k)=={'task','K','dup','parts','items','after','given'}
_s=open('mk363q.py').read();_o=_s[_s.index("for i in range(8):\n    z=np.load(D+f'E-0194/b/pr328"):_s.index("print('draws',len(X)")];_s=_s.replace(_o,"old=[n_]\n");sys.argv=['mk363q.py','show'];exec(compile(_s[:_s.index("out={};PA=")],'mk363q.py','exec'),globals())        # mk374.py's own way; left out: a print against the old prices of pr328, which changes no plan
name=_a[0];TASK=_k['task'];T={'zebra':16384,'kor':8192}[TASK];B=json.load(open(D+'E-0191/specs/an328_SP.json'));R=[];mm={};srt=lambda v:sorted(map(tuple,v));keep=lambda p:{u:p[u] for u in('state','kv','ev','reach')}
def cutsby(p):
    d={}
    for e in p['ev']:
        if e[1]=='s': d.setdefault(e[0],set()).add(tuple(e[2:]))
    return d
giv={}
if _k['given']:
    for s in range(4):
        f='gate322_h1r7' if s==0 else f'gate335_h1r7_{s}';sc=json.load(open(D+('E-0194/b/gate322_h1r7.score.json' if s==0 else f'E-0194/b/an328_U{s}.score.json')));sc={k.split('#')[0]:v for k,v in sc.items()}
        for l in open(D+f'E-0194/b/{f}.jsonl'):
            q=json.loads(l);k=q['rid'].split('#')[0]
            if q['stopped'] and sc.get(k,0)>0: giv.setdefault(k,[]).append(q['gen'])
for x in B['rows']:
    if not x['id'].startswith(TASK): continue
    P=len(x['prompt_ids']);assert x['max']==T
    if P not in mm:
        cap=.5*S.full(g,P+T);ss=S.plan(g,Q['SS'],P,T,cap);p=dict(DS=swap(ss,s_),CS=swap(ss,cs));assert all(S.check(g,q,P,T,cap)<=0 for q in p.values()) and p['DS']['reach']==p['CS']['reach'] and srt(p['DS']['state'])==srt(p['CS']['state']),x['id'];a,b=(cutsby(p[u]) for u in('DS','CS'));mm[P]=(cap,p,min(t for t in {*a,*b} if a.get(t)!=b.get(t)))
    cap,p,f=mm[P];r=dict(id=x['id'],group=x['group'],prompt_ids=x['prompt_ids'],seed=x['seed'],fork=int(f),max=f+_k['after'] if _k['after'] else T,cap=cap,plan={u:keep(v) for u,v in p.items()});assert f%9==8
    if _k['given']:
        G=[v for v in giv.get(x['id'],[]) if f+1<len(v)<=p['DS']['reach']]
        if not G: continue
        r['gen']=G[0]
    R.append(r)
if _k['items']: R=R[:_k['items']]
print(name,_k,len(R),'items, fork',[int(np.percentile([r['fork'] for r in R],q)) for q in(0,50,100)],'reach',[int(np.percentile([r['plan']['DS']['reach'] for r in R],q)) for q in(0,50,100)],'given texts, tokens after the fork',int(sum(len(r['gen'])-r['fork'] for r in R)) if _k['given'] else '-')
if 'show' not in _a:
    for i in range(_k['parts']): json.dump(dict(model=B['model'],stop=B['stop'],samp=B['samp'],K=_k['K'],dup=_k['dup'],check=300,args=_k,rows=R[i::_k['parts']]),open(D+f'E-0191/specs/an375_{name}_{i}.json','x'))
