"""mk429.py [write] (host; step 429; review 0102-0900 D1 + D2, attacked by Codex and Claude in consult c188): what does each WRITE RULE of the 8-bit state do to text length and right answers BEFORE anything is lowered, against the exact state in the same engine
Main-table items of 8K (200: 91 maths, 109 puzzles), up to 12,288 new tokens, NOTHING lowered (dummy table, never reached), KV 4 bit in all, prompt exact, nearest code, constants zero, one program (refill405.py, driver joint300, k429.sh), 60 slots, four draws an item: seeds of Og (arm letter 1) and of Ov (+5,000,000; letter 2)
 Ye Yf  state FP32 exact         Yw Yx  W1: matrix and waiting writes re-coded at every write        Yr Ys  R1: waiting writes as written, oldest folded, matrix rounded at every write (kern405.py)        Yn Yo  W9: waiting writes as written, all folded, matrix rounded once in 9 (published: PACE 2610.29545, LeapQuant 2609.38166)
 three W9 rows more in EVERY arm (rid c9r.., places 0, 60, 120; left out by grader and reader): the checks want a fold
 Oi     falling widths: Of (the method at .50, once in 9) on Ov's seeds, 100 slots, k399d.sh: with Of it makes four draws against Og, Ov (Codex: unchanged widths cannot tell whether the -7.25 of step 399 d was draws)
 s429   8 rows, two of each rule, 4 slots, 320 to 700 tokens (smoke)
Reading frozen in read429.py"""
import json,sys,mk399d as K
P=K.P;Z=json.load(open(P+'q179kwZ9.json'));h={q:v for q,v in Z.items() if q!='rows'};RULE=dict(e='each',w='each',r='roll',n='fill');SECOND=dict(e='f',w='x',r='s',n='o')
DUM=[[20480,{'l':[['V',0,1,3]]}]]
def row(y,src,arm,k,n=None):
    y=json.loads(json.dumps(y));m=y['meta'];assert y['rid'].count('79u50'+src)==1 and y['sched']==[[1,['rsr']]] and len(y['prompt_ids'])+y['n_end']<20000
    y['rid']=y['rid'].replace('79u50'+src,'79u50'+arm);m.update(tab=DUM,M=400000000,wr=RULE[k],phase='fold',arm='d79u50'+arm,label='step429',by=f'step 429: nothing lowered, write rule {k}')
    if k=='e': m.update(x=True,exact=1);y['sched']=[[1,['exact']]]
    if n: y['n_end']=n;m['last']=len(y['prompt_ids'])+n;m.pop('len0',None)
    return y
def spec(src,part,k):
    arm='Y'+(k if src=='Og' else SECOND[k]);X=json.load(open(f'{P}q179u50{src}{part}.json'))['rows'];assert len(X)==200;R=[row(y,src,arm,k) for y in X]
    for i in range(3): c=row(X[i],src,arm,'n');c['rid']='c9r_'+c['rid'];c['group']='c9r'+c['group'];R.insert(60*i,c)
    assert len({r['rid'] for r in R})==203;return f'q179u50{arm}{part}',dict(h,mf=60,rows=R)
if __name__=='__main__':
    S=dict(spec(s,p,k) for s in('Og','Ov') for p in '01' for k in 'ewrn')
    for p in '01':
        D=K.conv('u50',p);V=json.load(open(f'{P}q179u50Ov{p}.json'))['rows'];assert len(V)==len(D['rows'])
        for y,v in zip(D['rows'],V): assert y['prompt_ids']==v['prompt_ids'] and v['meta']['item']==y['meta']['item'];y['seed']=v['seed'];y['rid']=y['rid'].replace('79u50Of','79u50Oi');y['meta'].update(arm='d79u50Oi',label='step429',by="step 429: Of on Ov's seeds")
        S[f'q179u50Oi{p}']=D
    X=json.load(open(f'{P}q179u50Og0.json'))['rows'];S['s429']=dict(h,mf=4,rows=[row(X[i],'Og','Y'+k,k,n) for i,(k,n) in enumerate(zip('nwreenrw',(320,400,480,560,600,360,700,440)))])
    for n,s in S.items():
        print(n,len(s['rows']),s['mf'],s['driver'],{(r['meta']['wr'],r['meta'].get('x')):0 for r in s['rows']}.keys(),s['rows'][1]['rid'],s['rows'][1]['seed']);'write' in sys.argv and json.dump(s,open(P+'/'+n+'.json','x'))
