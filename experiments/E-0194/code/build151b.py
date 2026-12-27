"""build151b.py (container, CPU; step 151b; puzzle half of build147.py; pool147 and its generator file count as old): panel151b/pool151b.jsonl and 4 shards for ref151b.py"""
import json,re,glob,sys,os,random,hashlib,collections
from transformers import AutoTokenizer
A='/SSD/actquant_rloop/';X=A+'work/rloop/experiments/';P0=A+'E-0194/panel140/';P=A+'E-0194/panel151b/';B0=P0+'build/';J=lambda f:json.load(open(f));JL=lambda f:[json.loads(l) for l in open(f)]
sys.path[:0]=[X+'E-0087/code',X+'E-0074/code',X+'E-0068/code',X+'E-0099/code'];import finalize87 as F,tasks99
T=AutoTokenizer.from_pretrained(A+'models/q35_4b_w4awqclipstd_bf16');ids=lambda u:T(T.apply_chat_template([{'role':'user','content':u}],tokenize=False,add_generation_prompt=True,enable_thinking=True),add_special_tokens=False).input_ids
nz=lambda s:''.join(s.lower().split());hh=lambda s:hashlib.sha256(nz(s).encode()).hexdigest()[:16];cut=lambda u:u.split('Please reason step by step')[0];SUF='\nPlease reason step by step, and put your final answer within \\boxed{}.';C=collections.Counter
row=lambda g,i,idx,t,gold,lv,sub,pr,src,frm:dict(group=g,item=i,idx=idx,task=t,gold=gold,level=lv,subject=sub,prompt_ids=pr,src=src,source=frm,seed1=14000001+idx,seed2=15000004+idx)
# the prompt builder gives the stored ids of the older items (texts of 634 + 410 on file)
OF=JL(P0+'onfile140.jsonl');PO=JL(P0+'pool140.jsonl')+JL(A+'E-0194/panel147/pool147.jsonl');U={}
for f in('E-0194/MATH_FRESH194.json','E-0194/zebra_fresh194/ZEBRA_FRESH194.json','E-0187/zebra_fresh/fresh187/ZEBRA_FRESH187.json'): U.update({x['id']:x['user'] for x in J(A+f)})
U.update({x['id']:x['user'] for x in J(X+'E-0187/results/items_stage2.json')['fresh_math']})
for x in OF: assert ids(U[x['item']])==x['prompt_ids'],x['group']
print('prompt builder gives the stored prompt_ids of',len(OF),'items on file',dict(C((x['source'],x['task']) for x in OF)))
old={tuple(x['prompt_ids']) for x in OF+PO}
# puzzles
G=J(P+'zebra151/gen.json');assert open(P+'zebra151/UNIQUE_OK').read()==str(len(G));Zp=A+'E-0194/zebra_fresh194/';TP=json.loads(open(Zp+'tpl.json').read())
jt=lambda r:json.dumps(dict(reasoning='___',solution={f'House {i+1}':{c:'___' for c in r['solution']['header'][1:]} for i in range(int(r['size'].split('*')[0]))}),indent=4)
norm=lambda s:re.sub(r'\s+',' ',s.strip().lower());pz=lambda u:norm(re.search(r'# Puzzle to Solve \s*\n(.*?)\n\s*# Instruction',u,re.S)[1])
con=lambda p:(p.split('## clues:')[0],frozenset(re.split(r' ?\b\d+\. ',p.split('## clues:')[1])));sol=lambda s:json.dumps([s['header'],s['rows']]).lower()
O={norm(x['puzzle']) for x in J(Zp+'public.json')};OS=set();src=[]
for f in(A+'E-0168/items/ZEBRA_MANIFEST.json',A+'E-0168/items/smoke_zebra.json',A+'E-0169/p1/zebra8.json',A+'E-0169/p3/items_final/ZEBRA_MANIFEST169.json',X+'E-0172/results/lock/zebra/ZEBRA_MANIFEST172.json',X+'E-0176/results/lock/panel_zebra176.json',A+'E-0180/poc/zebra150.json',A+'E-0187/zebra_fresh/repro172/ZEBRA_MANIFEST172.json',A+'E-0187/zebra_fresh/fresh187/ZEBRA_FRESH187.json',Zp+'ZEBRA_FRESH194.json'):
    d=J(f);d=d if isinstance(d,list) else [y for v in d.values() if isinstance(v,list) for y in v];z=[x for x in d if isinstance(x,dict) and 'user' in x and '# Puzzle to Solve' in x['user']];O|={pz(x['user']) for x in z};OS|={sol(x['gold']) for x in z if isinstance(x.get('gold'),dict)};src.append((f.split('/')[-1],len(z)))
g0=J(P0+'zebra140/gen.json');O|={norm(x['puzzle']) for x in g0};OS|={sol(x['solution']) for x in g0};OS|={sol(x['gold']) for x in OF+PO if x['task']=='zebra'};src.append(('zebra140/gen.json',len(g0)))
g1=J(A+'E-0194/panel147/zebra147/gen.json');O|={norm(x['puzzle']) for x in g1};OS|={sol(x['solution']) for x in g1};src.append(('zebra147/gen.json',len(g1)))
OC={con(p) for p in O};n0=len(O);Z=[];dr=C()
for k,g in enumerate(G):
    u=TP.replace('{puzzle}',g['puzzle']).replace('{json_template}',jt(g));p=pz(u);assert p==norm(g['puzzle']) and g['id'].startswith('e151-')
    if p in O or con(p) in OC or sol(g['solution']) in OS: dr[g['size']]+=1;continue
    O.add(p);OC.add(con(p));OS.add(sol(g['solution']));s=g['solution'];hd=s['header'][1:];ans=lambda R:json.dumps(dict(reasoning='x',solution={f'House {i+1}':dict(zip(hd,r[1:])) for i,r in enumerate(R)}));assert tasks99.zebra_score(ans(s['rows']),s)['value']==1 and tasks99.zebra_score(ans(s['rows'][1:]+s['rows'][:1]),s)['value']==0,g['id']
    pr=ids(u)
    if len(pr)>1323: dr['prompt over the longest of N16']+=1;continue
    assert tuple(pr) not in old,g['id'];Z.append(row(f'f16z{1960000+k}','zebra|'+g['id'],1960000+k,'zebra',s,'zebra',g['size'],pr,'new','generator, seed 194151'))
print('new puzzles',len(Z),dict(C(x['subject'] for x in Z)),'| dropped, solution grid or clues as an older or earlier one',dict(dr),'| overlap of the rest 0 with',n0,'old and public puzzles by text, set of clues, solution grid; scorer: gold right, houses moved by one wrong, all | sources',src)
pool=Z;osd={x[s] for x in OF+PO for s in('seed1','seed2')};assert len({x['group'] for x in pool})==len(pool)==len({x['item'] for x in pool})==len({x['seed1'] for x in pool})==len({tuple(x['prompt_ids']) for x in pool});assert not {x[s] for x in pool for s in('seed1','seed2')}&osd and not {x['item'] for x in pool}&{x['item'] for x in OF+PO} and not {x['group'] for x in pool}&{x['group'] for x in OF+PO};a={x['idx']%1000000 for x in pool};assert len(a)==len(pool)
print('no id, group, prompt or seed shared with the',len(OF),'items on file (634 + 410) and the',len(PO),'of pool140')
R=random.Random(151);v={x['group']:R.random() for x in pool};K=4;od=sorted(pool,key=lambda x:(x['task'],x['level'],x['subject'] if x['task']=='zebra' else '',v[x['group']]));assert not glob.glob(P+'ref_*.jsonl'),'references on file: pool is frozen';os.makedirs(P+'shards',exist_ok=True)
W=lambda f,v:open(P+f,'w').writelines(json.dumps(x)+'\n' for x in v);W('pool151b.jsonl',pool);print('pool',len(pool),dict(C(x['task'] for x in pool)),'longest prompt',max(len(x['prompt_ids']) for x in pool))
for k in range(K): s=od[k::K];W(f'shards/shard_{k:02d}.jsonl',s);print(f'shard {k:02d}',len(s),'items',2*len(s),'texts',dict(C(x['task'] for x in s)))
print('BUILD DONE')
