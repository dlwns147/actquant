"""mk194fz.py ARM...: specs of 546 never-used ZebraLogic puzzles (ZEBRA_FRESH194.json, seed 194003), 7 chunks of 78 dealt round-robin, same row format as bF1_*, seed 500001 + idx for every arm -> E-0191/specs/bfz_{ARM}_{0k}.json. First checks: prompt builder reproduces a bF1 row; no puzzle or prompt occurs in the 546 of the benchmark, Z172 or the public 1,000"""
import json,re,sys,glob
from transformers import AutoTokenizer
B='/SSD/actquant_rloop/';T=AutoTokenizer.from_pretrained(B+'models/q35_4b_w4awqclipstd_bf16')
ids=lambda u:T(T.apply_chat_template([{'role':'user','content':u}],tokenize=False,add_generation_prompt=True,enable_thinking=True),add_special_tokens=False).input_ids
Z=json.load(open(B+'E-0194/zebra_fresh194/ZEBRA_FRESH194.json'));old={x['id']:x for x in json.load(open(B+'E-0187/zebra_fresh/fresh187/ZEBRA_FRESH187.json'))}
n=0
for k in range(8):
    for r in json.load(open(B+f'E-0191/specs/bF1_{k:02d}.json'))['rows']:
        if r['meta']['task']=='zebra': assert ids(old[r['meta']['item']]['user'])==r['prompt_ids'];n+=1
norm=lambda s:re.sub(r'\s+',' ',s.strip().lower());pz=lambda u:norm(re.search(r'# Puzzle to Solve \s*\n(.*?)\n\s*# Instruction',u,re.S)[1])
P={pz(x['user']) for x in old.values()}|{pz(x['user']) for x in json.load(open(B+'E-0187/zebra_fresh/repro172/ZEBRA_MANIFEST172.json'))}|{norm(x['puzzle']) for x in json.load(open(B+'E-0187/zebra_fresh/fresh187/public.json'))}
N=[pz(x['user']) for x in Z];assert len(set(N))==len(N)==546 and not set(N)&P;print('prompt builder reproduces',n,'rows; overlap 0 with',len(P),'puzzles')
rows=[dict(rid=f"fz{x['idx']}",group=f"fz{x['idx']}",prompt_ids=ids(x['user']),hist=[],kind='Q',t_b=1,actions=[],sched=[[1,['rsr']]],after='free',seed=500001+int(x['idx']),n_end=16384,klref=None,meta=dict(item=x['id'],idx=int(x['idx']),task='zebra',gold=x['gold'],label='fresh194',plan=None,bin=None,level='zebra',subject=x['subject'])) for x in Z]
for a in sys.argv[1:]:
    for k in range(7): json.dump(dict(plan=a,rows=[dict(r,rid=r['rid']+'_'+a,meta=dict(r['meta'],arm=a,plan=a)) for r in rows[k::7]]),open(B+f'E-0191/specs/bfz_{a}_{k:02d}.json','w'))
    print(a,len(rows))
