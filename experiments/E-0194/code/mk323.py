"""mk323.py (host): round i21 (1), step 323 L: NATURAL ANSWERS on LARGE puzzles (>= 25 cells) never used on this model, Nemotron-3-Nano-4B, cap .50 at prompt + 12,288, two seeds; specs an323_ARM.json (eng322d.py) and an323_U.json (gate322.py, uncompressed), items ../info323.json (gold too)
ITEMS all unused puzzles with houses x columns >= 25: ZEBRA_FRESH194 (own generator, public grammar) and the N4 / N16 items of step 179 (never run here). No choice by Nemotron's answers
ARMS SP stored-path price, one queue with KV | G2 GGA's head cost at SP's state bytes at every moment (the head choice alone) | J old price | P4 P5 P6 PM-KVQ on a fixed GGA+PW state of mean 4 / 5 / 6 bit (settled) | U uncompressed. One codec (plain, fold once in 9), one KV code. PF, GS left out: 4 % on the smaller puzzles
FROZEN 12-31 07:2x before output: right over all rows, not ended by 12,288 = wrong, bootstrap over puzzles. Room = U - best of P4 P5 P6: below 3 points the setting is closed for a score test. SP - G2 >= 3 with the interval above 0 = the score shows in answers; SP - best rival told likewise. Upper end of SP - G2 below 3 = the head order gives nothing here. Else one more seed, then parked"""
import json,glob,numpy as np,tokenizers,sol322c as S,mk322p as MP,mkgate322 as MG
D=S.D;T=12288;g=MP.g;H=MG.H;c=MG.C['nemo4b'];G=json.load(open(D+'E-0191/specs/gate322_nemo4b.json'));used={r['rid'] for r in G['rows']}|set(MP.I['A'])|set(MP.I['B'])|set(MP.I['C'])
QT=tokenizers.Tokenizer.from_file(D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');NT=tokenizers.Tokenizer.from_file(H+c['dir']+'/tokenizer.json');it={};a='<|im_start|>user\n'
for i in json.load(open(D+'E-0194/zebra_fresh194/ZEBRA_FRESH194.json')):
    if eval(i['subject'])>=25: it['zebra|'+i['id']]=dict(user=i['user'],gold=i['gold'],size=i['subject'],src='fresh194')
for p in ('q179a50N0','q179c50N0'):
    for r in json.load(open(D+f'E-0191/specs/{p}.json'))['rows']:
        m=r['meta'];k=f"zebra|{m['item']}"
        if m['task']=='zebra' and eval(m['subject'])>=25 and k not in it:
            s=QT.decode(r['prompt_ids'],skip_special_tokens=False);assert s.startswith(a);s=s[len(a):];it[k]=dict(user=s[:s.rindex('<|im_end|>\n<|im_start|>assistant')],gold=m['gold'],size=m['subject'],src=p)
it={k:v for k,v in it.items() if k not in used};w={b:S.gga(g,MP.c,b) for b in(4,5,6)};A={x:[] for x in('SP','G2','J','P4','P5','P6')};M={};U=[];fd=[];re={x:[] for x in A}
for n,(k,v) in enumerate(sorted(it.items())):
    ids=NT.encode(c['f'](v['user'],1),add_special_tokens=False).ids;P=len(ids)
    if P not in M:
        cap=.5*S.full(g,P+T);sp=S.plan(g,MP.Q['SP'],P,T,cap);p=dict(SP=sp,J=S.plan(g,MP.Q['J'],P,T,cap),G2=S.follow(g,MP.QG,sp),**{f'P{b}':S.plan(g,MP.Q['J'],P,T,cap,w[b],True) for b in w});assert max(S.check(g,q,P,T,cap) for q in p.values())<=0;M[P]=(cap,p)
    cap,p=M[P];x,y=({json.dumps(e) for e in p[z]['ev'] if e[1]=='s'} for z in('SP','G2'));df=[json.loads(e)[0] for e in x^y];fd.append(min(df) if df else T);same=sorted(map(tuple,p['SP']['state']))==sorted(map(tuple,p['G2']['state']));fd[-1]=fd[-1] if same else 0
    for z in(0,1):
        sd=3230000+2*n+z;U.append(dict(rid=f'{k}#{z}',task='zebra',item=k,prompt_ids=ids,seed=sd,max=T))
        for q in A: A[q].append(dict(id=f'{k}#{z}',group=k,prompt_ids=ids,seed=sd,max=T,cap=cap,plan={u:p[q][u] for u in('state','kv','ev','reach')}));re[q].append(p[q]['reach'])
for q,R in A.items(): json.dump(dict(model='/dev/shm/aqrl_hyb/nemo4b',stop=G['stop'],samp=G['samp'],slots=48,rows=R),open(D+f'E-0191/specs/an323_{q}.json','x'));print(q,len(R),'rows, reach',min(re[q]),int(np.mean(re[q])),max(re[q]),'end',next(iter(M.values()))[1][q]['end'])
json.dump(dict(G,rows=U),open(D+'E-0191/specs/an323_U.json','x'));json.dump(it,open('../info323.json','x'));import collections
print(len(it),'puzzles',collections.Counter(v['size'] for v in it.values()),collections.Counter(v['src'] for v in it.values()),'first token where SP and G2 differ in a state cut: median',np.median(fd),'range',min(fd),max(fd))
