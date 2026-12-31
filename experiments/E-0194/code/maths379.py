"""maths379.py (host): why does X lose maths to PM-KVQ on GGA+PW mean 5 bit at 8K .60 (p183 point 1)? Files only.
(1) which state heads each rival plan holds at 2 bit from the start, against the 162 slow heads of step 224 whose early 2-bit cut shortens maths; X's own widths along the text
(2) maths texts of X, E, F, W, N: ended, first token where the gold answer stands in a \\boxed or 'answer is', tokens after it, repeated 32-grams per quarter"""
import json,re,numpy as np,tokenizers
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';W=json.load(open('wid214.json'));S=np.zeros(768,bool);S[[int(h) for h in np.load(D+'E-0194/sets220.npz')['slow162']]]=1
for k in('G79g4','G79g5','G79g6'): w=np.array(W[k]);print(k,'slow 162 at 2 / 3 / 4 / 6 / 8 bit',[int((w[S]==b).sum()) for b in(2,3,4,6,8)],'mean',w[S].mean().round(2),'| other 606 mean',w[~S].mean().round(2))
J=json.load(open(D+'E-0191/specs/q179u60X0.json'));r=J['rows'][0];m=r['meta'];w=np.full(768,8);p=len(r['prompt_ids']);print('X, one row, prompt',p,'last',m['last'],'number of cut times',len(m['tab']))
for t,e in m['tab']:
    for b,h in e.get('m',[]): w[h]=b
    if e is m['tab'][-1][1] or (m['tab'].index([t,e])%max(1,len(m['tab'])//8)==0): print('  token',t-p,'state mean',w.mean().round(2),'slow',w[S].mean().round(2),'slow at 2 bit',int((w[S]==2).sum()),'KV cuts here',len(e)-('m' in e))
T=tokenizers.Tokenizer.from_file(D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');R={}
for a in 'XEFWN':
    G=json.load(open(D+f'E-0194/b/results/side_q179u60{a}.json'))['rows'];o=[]
    for s in '01':
        meta={x['rid']:x['meta'] for x in json.load(open(D+f'E-0191/specs/q179u60{a}{s}.json'))['rows']}
        for q in map(json.loads,open(D+f'E-0194/b/q179u60{a}{s}.jsonl')):
            M=meta[q['rid']]
            if M['task']!='math': continue
            g=str(M['gold']).strip();t=T.decode(q['gen']);k=re.escape(g);hit=re.search(r'(?:boxed\{\s*'+k+r'\s*\}|[Aa]nswer(?: is)?[:\s*$]*'+k+r'(?![\d/.]))',t);pos=len(T.encode(t[:hit.start()],add_special_tokens=False).ids) if hit else None
            n=len(q['gen']);seen=set();rep=np.zeros(n,bool);x=q['gen']
            for i in range(0,n-32):
                y=tuple(x[i:i+32]); rep[i]=y in seen;seen.add(y)
            o.append((q['rid'].split('_')[0]+s,n,q['stopped'],pos,[float(z.mean()) for z in np.array_split(rep,4)],'</think>' in t))
    R[a]={x[0]:x for x in o};e=[x for x in o if x[2]];u=[x for x in o if not x[2]];print(a,'maths',len(o),'stopped',len(e),'median tokens',int(np.median([x[1] for x in o])),'| of those not stopped',len(u),': gold answer already stated',sum(x[3] is not None for x in u),'at token (median)',int(np.median([x[3] for x in u if x[3] is not None] or [0])),'closed thinking',sum(x[5] for x in u),'| repeated 32-grams a quarter, not stopped',np.round(np.mean([x[4] for x in u],0),3).tolist(),'stopped',np.round(np.mean([x[4] for x in e],0),3).tolist(),'| stated anywhere',sum(x[3] is not None for x in o),'median first statement',int(np.median([x[3] for x in o if x[3] is not None])))
a,b=R['X'],R['E'];K=[k for k in a if k in b];d=[k for k in K if b[k][2] and not a[k][2]];c=[k for k in K if a[k][2] and not b[k][2]];print('E stops, X not:',len(d),'X had stated the gold answer in',sum(a[k][3] is not None for k in d),'| X stops, E not:',len(c),'E had stated it in',sum(b[k][3] is not None for k in c))
json.dump({k:{i:v for i,v in x.items()} for k,x in R.items()},open('../maths379.json','w'))
