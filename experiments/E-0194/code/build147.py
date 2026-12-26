"""build147.py [MARK] (container, CPU; step 147; copy of build140.py, only what F4 needs): pool147.jsonl and the shards of ref147.py. Prompts, answer-form bounds, checker test, row fields and the seeds rule (seed1 = 14000001 + idx, seed2 = 15000004 + idx) as build140.py. Uses panel140/build/done_*.jsonl (use scan of step 140), panel147/build/new.jsonl and new_rest.jsonl (scan147.py: everything since, parked and linked files; panel140/build = that scan's own notes), mathtest.json, zebra147/gen.json
MATHS: MATH test, levels 3 to 5. NO such problem is in no list at all: E-0111 listed the whole test split, and ran one text of its uncompressed-state reference on each (A0: 4-bit weights, BF16 KV, FP32 state, cap 16,384) as a length screen. New here = as in build140.py: in no file of ours apart from those listings and that screen, so on no compressed arm, in no selection by score, in no calibration; by id AND by problem text. E-0111 took all of 4,096..16,383 for its own arms, so what is left ended under 4,096 there or hit its cap. Taken: all that ended under 4,096 (the capped ones hold about 1 in 165, ref140 'new' maths b). Screen lengths only; its right / wrong is not read"""
import json,re,glob,sys,os,random,hashlib,collections
from transformers import AutoTokenizer
A='/SSD/actquant_rloop/';X=A+'work/rloop/experiments/';P0=A+'E-0194/panel140/';P=A+'E-0194/panel147/';B0=P0+'build/';J=lambda f:json.load(open(f));JL=lambda f:[json.loads(l) for l in open(f)]
sys.path[:0]=[X+'E-0087/code',X+'E-0074/code',X+'E-0068/code',X+'E-0099/code'];import finalize87 as F,tasks99
T=AutoTokenizer.from_pretrained(A+'models/q35_4b_w4awqclipstd_bf16');ids=lambda u:T(T.apply_chat_template([{'role':'user','content':u}],tokenize=False,add_generation_prompt=True,enable_thinking=True),add_special_tokens=False).input_ids
nz=lambda s:''.join(s.lower().split());hh=lambda s:hashlib.sha256(nz(s).encode()).hexdigest()[:16];cut=lambda u:u.split('Please reason step by step')[0];SUF='\nPlease reason step by step, and put your final answer within \\boxed{}.';C=collections.Counter
row=lambda g,i,idx,t,gold,lv,sub,pr,src,frm:dict(group=g,item=i,idx=idx,task=t,gold=gold,level=lv,subject=sub,prompt_ids=pr,src=src,source=frm,seed1=14000001+idx,seed2=15000004+idx)
# the prompt builder gives the stored ids of the older items (texts of 634 + 410 on file)
OF=JL(P0+'onfile140.jsonl');PO=JL(P0+'pool140.jsonl');U={}
for f in('E-0194/MATH_FRESH194.json','E-0194/zebra_fresh194/ZEBRA_FRESH194.json','E-0187/zebra_fresh/fresh187/ZEBRA_FRESH187.json'): U.update({x['id']:x['user'] for x in J(A+f)})
U.update({x['id']:x['user'] for x in J(X+'E-0187/results/items_stage2.json')['fresh_math']})
for x in OF: assert ids(U[x['item']])==x['prompt_ids'],x['group']
print('prompt builder gives the stored prompt_ids of',len(OF),'items on file',dict(C((x['source'],x['task']) for x in OF)))
# use of MATH items: scan of step 140 + new files
LIST=re.compile(r'pool111_math|cov111\.json|E-0099/(items|manifest|results/probes)|pool120|MATH_LEFT194|used196|screen118_|screen_A0_lengths|strata118|src162|class162|panel140/build/|/screen/|p7screen');uid=set();ut=set();lst=C();N=0;SF=sorted(glob.glob(B0+'done_*.jsonl'))+[P+'build/new.jsonl',P+'build/new_rest.jsonl'];assert len(SF)==5
for f in SF:
    for p,s,_ in JL(f):
        N+=1;assert s is not None,('unreadable',p,_)
        if LIST.search(p): lst[re.sub(r'.*(actquant_rloop|experiments|qtopics)/','',p)]+=len(s);continue
        uid|={i for i in s if i[0]!='T'};ut|={i[1:] for i in s if i[0]=='T'}
TE=J(B0+'mathtest.json');m5={hh(json.loads(l)['problem']) for l in open(A+'E-0099/data/math500_data/test.jsonl')};ut|=m5|{hh(cut(U[x['item']])) for x in OF if x['task']=='math'};ix={f"math|{x['idx']}":hh(x['problem']) for x in TE};ut|={ix[i] for i in uid if i in ix}
print('files scanned',N,'| ids in use',len(uid),'| texts in use',len(ut),'| listings and length screens not counted as use:',len([k for k,v in lst.items() if v]),[k for k,v in lst.most_common(30) if v])
COV={k:(v['a0_len'],v['a0_capped']) for k,v in J(X+'E-0111/results/gs15/items/cov111.json').items()}
okg=lambda g:bool(g and g.strip()) and len(g)<=62 and '\\text' not in g
sc=lambda t,gold:F.score(dict(model='hybrid',bench='math',gen_ids=T('ok\n</think>\n\n'+t,add_special_tokens=False).input_ids+[248046],gold=gold),24576,T)['correct']
old={tuple(x['prompt_ids']) for x in OF+PO};M=[];h=set();w=C()
for x in sorted((x for x in TE if x['level'] in('Level 3','Level 4','Level 5')),key=lambda x:hashlib.sha256(f"147math|{x['idx']}".encode()).hexdigest()):
    i=f"math|{x['idx']}";q=hh(x['problem']);w['test, levels 3 to 5']+=1
    if q in m5: w['MATH-500']+=1;continue
    if q in ut or i in uid: w['used']+=1;continue
    if i not in COV: w['no screen length']+=1;continue
    if COV[i][1]: w['at the cap of the E-0111 length screen']+=1;continue
    assert COV[i][0]<=4096,(i,COV[i])
    if q in h: w['twice']+=1;continue
    if not okg(x['gold']): w['answer form']+=1;continue
    pr=ids(x['problem']+SUF)
    if len(pr)>1000: w['long prompt']+=1;continue
    if not sc('The answer is $\\boxed{'+x['gold']+'}$.',x['gold']) or sc('The answer is $\\boxed{'+x['gold']+'1}$.',x['gold']): w['checker']+=1;continue
    assert tuple(pr) not in old,i;h.add(q);w['TAKEN']+=1;M.append(dict(row(f"f4m{400000+x['idx']}",i,400000+x['idx'],'math',x['gold'],x['level'],x['subject'],pr,'new','MATH test, under 4,096 in the E-0111 length screen'),screen=COV[i][0]))
print('maths',dict(w),dict(C((x['level'],'1-2K' if x['screen']<2048 else '2-4K') for x in M)))
# puzzles
G=J(P+'zebra147/gen.json');assert open(P+'zebra147/UNIQUE_OK').read()==str(len(G));Zp=A+'E-0194/zebra_fresh194/';TP=json.loads(open(Zp+'tpl.json').read())
jt=lambda r:json.dumps(dict(reasoning='___',solution={f'House {i+1}':{c:'___' for c in r['solution']['header'][1:]} for i in range(int(r['size'].split('*')[0]))}),indent=4)
norm=lambda s:re.sub(r'\s+',' ',s.strip().lower());pz=lambda u:norm(re.search(r'# Puzzle to Solve \s*\n(.*?)\n\s*# Instruction',u,re.S)[1])
con=lambda p:(p.split('## clues:')[0],frozenset(re.split(r' ?\b\d+\. ',p.split('## clues:')[1])));sol=lambda s:json.dumps([s['header'],s['rows']]).lower()
O={norm(x['puzzle']) for x in J(Zp+'public.json')};OS=set();src=[]
for f in(A+'E-0168/items/ZEBRA_MANIFEST.json',A+'E-0168/items/smoke_zebra.json',A+'E-0169/p1/zebra8.json',A+'E-0169/p3/items_final/ZEBRA_MANIFEST169.json',X+'E-0172/results/lock/zebra/ZEBRA_MANIFEST172.json',X+'E-0176/results/lock/panel_zebra176.json',A+'E-0180/poc/zebra150.json',A+'E-0187/zebra_fresh/repro172/ZEBRA_MANIFEST172.json',A+'E-0187/zebra_fresh/fresh187/ZEBRA_FRESH187.json',Zp+'ZEBRA_FRESH194.json'):
    d=J(f);d=d if isinstance(d,list) else [y for v in d.values() if isinstance(v,list) for y in v];z=[x for x in d if isinstance(x,dict) and 'user' in x and '# Puzzle to Solve' in x['user']];O|={pz(x['user']) for x in z};OS|={sol(x['gold']) for x in z if isinstance(x.get('gold'),dict)};src.append((f.split('/')[-1],len(z)))
g0=J(P0+'zebra140/gen.json');O|={norm(x['puzzle']) for x in g0};OS|={sol(x['solution']) for x in g0};OS|={sol(x['gold']) for x in OF+PO if x['task']=='zebra'};src.append(('zebra140/gen.json',len(g0)))
OC={con(p) for p in O};n0=len(O);Z=[];dr=C()
for k,g in enumerate(G):
    u=TP.replace('{puzzle}',g['puzzle']).replace('{json_template}',jt(g));p=pz(u);assert p==norm(g['puzzle']) and g['id'].startswith('e147-')
    if p in O or con(p) in OC or sol(g['solution']) in OS: dr[g['size']]+=1;continue
    O.add(p);OC.add(con(p));OS.add(sol(g['solution']));s=g['solution'];hd=s['header'][1:];ans=lambda R:json.dumps(dict(reasoning='x',solution={f'House {i+1}':dict(zip(hd,r[1:])) for i,r in enumerate(R)}));assert tasks99.zebra_score(ans(s['rows']),s)['value']==1 and tasks99.zebra_score(ans(s['rows'][1:]+s['rows'][:1]),s)['value']==0,g['id']
    pr=ids(u);assert len(pr)<=1000 and tuple(pr) not in old,(g['id'],len(pr));Z.append(row(f'f4z{1950000+k}','zebra|'+g['id'],1950000+k,'zebra',s,'zebra',g['size'],pr,'new','generator, seed 194147'))
print('new puzzles',len(Z),dict(C(x['subject'] for x in Z)),'| dropped, solution grid or clues as an older or earlier one',dict(dr),'| overlap of the rest 0 with',n0,'old and public puzzles by text, set of clues, solution grid; scorer: gold right, houses moved by one wrong, all | sources',src)
pool=M+Z;osd={x[s] for x in OF+PO for s in('seed1','seed2')};assert len({x['group'] for x in pool})==len(pool)==len({x['item'] for x in pool})==len({x['seed1'] for x in pool})==len({tuple(x['prompt_ids']) for x in pool});assert not {x[s] for x in pool for s in('seed1','seed2')}&osd and not {x['item'] for x in pool}&{x['item'] for x in OF+PO} and not {x['group'] for x in pool}&{x['group'] for x in OF+PO};a={x['idx']%1000000 for x in pool};assert len(a)==len(pool)
print('no id, group, prompt or seed shared with the',len(OF),'items on file (634 + 410) and the',len(PO),'of pool140')
R=random.Random(147);v={x['group']:R.random() for x in pool};K=6;od=sorted(pool,key=lambda x:(x['task'],x['level'],x['subject'] if x['task']=='zebra' else '',v[x['group']]));assert not glob.glob(P+'ref_*.jsonl'),'references on file: pool is frozen';os.makedirs(P+'shards',exist_ok=True)
W=lambda f,v:open(P+f,'w').writelines(json.dumps(x)+'\n' for x in v);W('pool147.jsonl',pool);print('pool',len(pool),dict(C(x['task'] for x in pool)),'longest prompt',max(len(x['prompt_ids']) for x in pool))
for k in range(K): s=od[k::K];W(f'shards/shard_{k:02d}.jsonl',s);print(f'shard {k:02d}',len(s),'items',2*len(s),'texts',dict(C(x['task'] for x in s)))
print('BUILD DONE')
