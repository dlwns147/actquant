"""build140.py (container; step 140): pool140.jsonl (new maths, new puzzles, the 211 items on file not ended by 16,384 in both runs of the original), onfile140.jsonl (all 634 + 410 with the two lengths), 16 shards of the same mix. Uses build/done_*.jsonl (scan140b.py), build/mathtest.json, zebra140/gen.json
NO level 4 or 5 problem of MATH is untouched: every one was once run by a length screen of the uncompressed state (E-0111, E-0118, E-0169: 4-bit weights, BF16 KV, FP32 state, cap 16,384), and those that ended in the middle lengths went into panels. New here = in no file of ours apart from listings and these screens: never scored on a compressed arm, selected on or calibrated on.
Maths, levels 4 and 5 as the 200 of the second pool, in this order until 700: (a) MATH train left over by the screen of E-0118 (its run hit the cap or was under 2,048, not recorded which; the source of the 200); (b) MATH train, at the cap or 12-16K in the screen of E-0169; (c) MATH test, at the cap in the screen of E-0111"""
import json,re,glob,sys,os,random,hashlib,collections
from transformers import AutoTokenizer
A='/SSD/actquant_rloop/';X=A+'work/rloop/experiments/';P=A+'E-0194/panel140/';B=P+'build/';J=lambda f:json.load(open(f));JL=lambda f:[json.loads(l) for l in open(f)]
sys.path[:0]=[X+'E-0087/code',X+'E-0074/code',X+'E-0068/code',X+'E-0099/code'];import finalize87 as F,tasks99
T=AutoTokenizer.from_pretrained(A+'models/q35_4b_w4awqclipstd_bf16');ids=lambda u:T(T.apply_chat_template([{'role':'user','content':u}],tokenize=False,add_generation_prompt=True,enable_thinking=True),add_special_tokens=False).input_ids
nz=lambda s:''.join(s.lower().split());hh=lambda s:hashlib.sha256(nz(s).encode()).hexdigest()[:16];cut=lambda u:u.split('Please reason step by step')[0];SUF='\nPlease reason step by step, and put your final answer within \\boxed{}.'
# items on file
rows={}
for g in('bd38S_*','bd15AS_0?'):
    for f in sorted(glob.glob(A+f'E-0191/specs/{g}.json')):
        for x in J(f)['rows']: rows.setdefault(x['group'],(x,634 if 'bd38S' in g else 410))
assert collections.Counter(v[1] for v in rows.values())=={634:634,410:410};LN=collections.defaultdict(list)
for s in(1,2):
    for r in JL(A+f'E-0194/b/ref130_{s}.jsonl'): LN[r['group']].append((len(r['gen']),bool(r['stopped'])))
    for t in('math','zebra'):
        for r in JL(A+f'E-0194/b/results/rows_{("REF","REF2")[s-1]}_{t}.jsonl'): LN[r['id']].append((len(r['gen_ids']),not r['hit_cap']))
assert set(LN)==set(rows) and all(len(v)==2 for v in LN.values())
# the prompt builder gives the ids of the items on file
U={}
for f in('E-0194/MATH_FRESH194.json','E-0194/zebra_fresh194/ZEBRA_FRESH194.json','E-0187/zebra_fresh/fresh187/ZEBRA_FRESH187.json'): U.update({x['id']:x['user'] for x in J(A+f)})
U.update({x['id']:x['user'] for x in J(X+'E-0187/results/items_stage2.json')['fresh_math']});n=collections.Counter()
for x,p in rows.values(): assert ids(U[x['meta']['item']])==x['prompt_ids'],x['group'];n[p,x['meta']['task']]+=1
print('prompt builder gives the stored prompt_ids of',dict(n))
row=lambda g,i,idx,t,gold,lv,sub,pr,src,frm:dict(group=g,item=i,idx=idx,task=t,gold=gold,level=lv,subject=sub,prompt_ids=pr,src=src,source=frm,seed1=14000001+idx,seed2=15000004+idx)
old=[dict(row(g,x['meta']['item'],int(x['meta']['idx']),x['meta']['task'],x['meta']['gold'],x['meta']['level'],x['meta']['subject'],x['prompt_ids'],'on file','benchmark 634' if p==634 else 'second pool'),len1=LN[g][0][0],len2=LN[g][1][0],ended=sum(e for _,e in LN[g]),cap=16384) for g,(x,p) in rows.items()]
re_=[x for x in old if x['ended']<2];print('on file, not both ended by 16,384:',len(re_),dict(collections.Counter((x['source'],x['task'],x['ended']) for x in re_)));assert len(re_)==211
# maths
LIST=re.compile(r'pool111_math|cov111\.json|E-0099/(items|manifest|results/probes)|pool120|MATH_LEFT194|used196|screen118_|screen_A0_lengths|strata118|src162|class162|panel140|/screen/|p7screen');uid=set();ut=set();skip=[];seen=collections.defaultdict(list);N=0
for f in glob.glob(B+'done_*.jsonl'):
    for p,s,_ in JL(f):
        N+=1
        if s is None: print('UNREADABLE',p,_);continue
        if not s: continue
        if LIST.search(p): skip.append((p.split('actquant_rloop/')[-1].split('experiments/')[-1],len(s)));continue
        for i in s: seen[i].append(p)
        uid|={i for i in s if i[0]!='T'};ut|={i[1:] for i in s if i[0]=='T'}
DN={p for f in glob.glob(B+'done_*.jsonl') for p,_,_ in JL(f)};lack=[p for k in range(3) for _,p in J(B+f'list_{k}.json') if p not in DN];assert not lack or os.environ.get('DRY'),('scan not complete',len(lack),lack[:3])
print('files scanned',N,'| ids',len(uid),'texts',len(ut),'| listings not counted as use:',len(skip),sorted(skip,key=lambda x:-x[1])[:40])
m5={hh(json.loads(l)['problem']) for l in open(A+'E-0099/data/math500_data/test.jsonl')};PO=J(X+'E-0120/results/gs15/items/pool120.json');TE=J(B+'mathtest.json')
ut|=m5|{hh(cut(U[x['meta']['item']])) for x,_ in rows.values() if x['meta']['task']=='math'};id2={x['id']:hh(cut(x['user'])) for x in PO};id2.update({f"math|{x['idx']}":hh(x['problem']) for x in TE});ut|={id2[i] for i in uid if i in id2};print('used problem texts in all',len(ut),'| MATH-500',len(m5))
LEFT=J(A+'E-0194/MATH_LEFT194.json');scr={x['id'] for k in('capped','2-16K') for x in LEFT[k]};COV=J(X+'E-0111/results/gs15/items/cov111.json');free={x['id'] for x in LEFT['unscreened']}
okg=lambda g:bool(g and g.strip()) and len(g)<=62 and '\\text' not in g      # the bounds of the 200 on file
c={'a':[],'b':[],'c':[]}
for x in PO:
    if x['level'] in('Level 4','Level 5'): c['a' if x['id'] in free else 'b' if x['id'] in scr else 'x'].append(dict(id=x['id'],idx=int(x['idx']),user=x['user'],gold=x['gold'],level=x['level'],subject=x['subject'])) if x['id'] in free|scr else None
for x in TE:
    if x['level'] in('Level 4','Level 5') and COV.get(f"math|{x['idx']}",{}).get('a0_capped'): c['c'].append(dict(id=f"math|{x['idx']}",idx=400000+x['idx'],user=x['problem']+SUF,gold=x['gold'],level=x['level'],subject=x['subject']))
sc=lambda t,gold:F.score(dict(model='hybrid',bench='math',gen_ids=T('ok\n</think>\n\n'+t,add_special_tokens=False).input_ids+[248046],gold=gold),24576,T)['correct']
M=[];h=set();NM=dict(a='MATH train, left by the E-0118 length screen',b='MATH train, at the cap or 12-16K in the E-0169 length screen',c='MATH test, at the cap in the E-0111 length screen')
for k in 'abc':
    w=collections.Counter();v=sorted(c[k],key=lambda x:hashlib.sha256(('140'+x['id']).encode()).hexdigest())
    for x in v:
        q=hh(cut(x['user']))
        if q in ut or x['id'] in uid: w['used']+=1;continue
        if q in h: w['twice']+=1;continue
        if not okg(x['gold']): w['answer form']+=1;continue
        pr=ids(x['user'])
        if len(pr)>1500: w['long prompt']+=1;continue
        if not sc('The answer is $\\boxed{'+x['gold']+'}$.',x['gold']) or sc('The answer is $\\boxed{'+x['gold']+'1}$.',x['gold']): w['checker']+=1;continue
        h.add(q);w['free']+=1
        if len(M)<700: w['taken']+=1;M.append(row(f"p4m{x['idx']}",x['id'],x['idx'],'math',x['gold'],x['level'],x['subject'],pr,'new',NM[k]))
    print('maths',k,NM[k],len(v),dict(w))
print('new maths',len(M),dict(collections.Counter(x['level'] for x in M)))
# puzzles
G=J(P+'zebra140/gen.json');assert open(P+'zebra140/UNIQUE_OK').read()==str(len(G));Zp=A+'E-0194/zebra_fresh194/';TP=open(Zp+'tpl.json').read();TP=json.loads(TP)
jt=lambda r:json.dumps(dict(reasoning='___',solution={f'House {i+1}':{c:'___' for c in r['solution']['header'][1:]} for i in range(int(r['size'].split('*')[0]))}),indent=4)
norm=lambda s:re.sub(r'\s+',' ',s.strip().lower());pz=lambda u:norm(re.search(r'# Puzzle to Solve \s*\n(.*?)\n\s*# Instruction',u,re.S)[1])
con=lambda p:(p.split('## clues:')[0],frozenset(re.split(r' ?\b\d+\. ',p.split('## clues:')[1])));sol=lambda s:json.dumps([s['header'],s['rows']]).lower()
O={norm(x['puzzle']) for x in J(Zp+'public.json')};OS=set();src=[]
for f in(A+'E-0168/items/ZEBRA_MANIFEST.json',A+'E-0168/items/smoke_zebra.json',A+'E-0169/p1/zebra8.json',A+'E-0169/p3/items_final/ZEBRA_MANIFEST169.json',X+'E-0172/results/lock/zebra/ZEBRA_MANIFEST172.json',X+'E-0176/results/lock/panel_zebra176.json',A+'E-0180/poc/zebra150.json',A+'E-0187/zebra_fresh/repro172/ZEBRA_MANIFEST172.json',A+'E-0187/zebra_fresh/fresh187/ZEBRA_FRESH187.json',Zp+'ZEBRA_FRESH194.json'):
    d=J(f);d=d if isinstance(d,list) else [y for v in d.values() if isinstance(v,list) for y in v];z=[x for x in d if isinstance(x,dict) and 'user' in x and '# Puzzle to Solve' in x['user']];O|={pz(x['user']) for x in z};OS|={sol(x['gold']) for x in z if isinstance(x.get('gold'),dict)};src.append((f.split('/')[-1],len(z)))
OC={con(p) for p in O};Z=[];tw=0
for k,g in enumerate(G):
    u=TP.replace('{puzzle}',g['puzzle']).replace('{json_template}',jt(g));p=pz(u);assert p==norm(g['puzzle']) and p not in O and con(p) not in OC and sol(g['solution']) not in OS,g['id'];O.add(p);OC.add(con(p));OS.add(sol(g['solution']))
    s=g['solution'];hd=s['header'][1:];ans=lambda R:json.dumps(dict(reasoning='x',solution={f'House {i+1}':dict(zip(hd,r[1:])) for i,r in enumerate(R)}));assert tasks99.zebra_score(ans(s['rows']),s)['value']==1 and tasks99.zebra_score(ans(s['rows'][1:]+s['rows'][:1]),s)['value']==0,g['id']
    Z.append(row(f'p4z{1940000+k}','zebra|'+g['id'],1940000+k,'zebra',s,'zebra',g['size'],ids(u),'new','generator, seed 194140'))
print('new puzzles',len(Z),dict(collections.Counter(x['subject'] for x in Z)),'| overlap 0 with',len(O)-len(Z),'old and public puzzles by text, by set of clues and by solution grid; scorer: gold right, houses moved by one wrong, all | sources',src)
# shards
if os.environ.get('DRY'): print('DRY RUN, nothing written');sys.exit()
pool=M+Z+[{k:v for k,v in x.items() if k not in('len1','len2','ended','cap')} for x in re_];assert len({x['group'] for x in pool})==len(pool)==len({x['item'] for x in pool})==len({x['seed1'] for x in pool})
R=random.Random(140);w={x['group']:R.random() for x in pool};K=16;od=sorted(pool,key=lambda x:(x['src'],x['task'],x['source'] if x['task']=='math' else '',x['level'],x['subject'] if x['task']=='zebra' else '',w[x['group']]));os.makedirs(P+'shards',exist_ok=True)
W=lambda f,v:open(P+f,'w').writelines(json.dumps(x)+'\n' for x in v)
assert not glob.glob(P+'ref_*.jsonl'),'references on file: pool is frozen'
W('pool140.jsonl',pool);W('onfile140.jsonl',old);print('pool',len(pool),dict(collections.Counter((x['src'],x['task']) for x in pool)),'longest prompt',max(len(x['prompt_ids']) for x in pool))
for k in range(K): v=od[k::K];W(f'shards/shard_{k:02d}.jsonl',v);print(f'shard {k:02d}',len(v),'items',2*len(v),'texts',dict(sorted(collections.Counter(x['src']+' '+x['task'] for x in v).items())))
print('BUILD DONE')
