"""mk380q.py [dry] (host, CPU, seconds): specs of step 380 for price380.py, Qwen3.5-4B. dry = print, write nothing. Never replaces a file
TEXTS  16 CALIBRATION texts, 3,072 new tokens each, the W4 model's own uncompressed output from the same files by the same rules as mk373.py: the NEXT four of each kind after the four step 373 took (377 used the same 16), in file order, no look at any KL
       puzzles: BBEH zebra puzzles of the same wording as 373's (prompts share 367 to 380 of the 388 5-token pieces its four have in common; all other BBEH prompts at most 114): bbeh 205 265 403 414
       maths: development prompts, the constants w, U may stem from this pool (as in 373); groups priced in r104_0, r104_1 left out
SPECS  pr380_q35_0 .. 3, one text of each kind a part, 8 label draws | pr380_q35_s = smoke, the counter text of part 0 alone (longest prompt), full length"""
import json,os,sys
s=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'mk373.py')).read();exec(compile(s[s.index('import json,sys'):s.index('ZEB=')],'mk373','exec'))
used=[r for i in range(16) for r in json.load(open(S+f'rq373_{i}.json'))['rows']];ids={r['rid'] for r in used};pr={tuple(r['prompt_ids']) for r in used};Z={f'bbeh|{i}' for i in(205,265,403,414)}
C=[ref306(lambda r:r['id'] in Z),maths(),ref306(lambda r:r['id'].startswith('kor|logic') and r['stopped']),counters()];N=('puzzle','maths','KOR logic','counter');C=[[x for x in c if x['rid'] not in ids and tuple(x['prompt_ids']) not in pr][:4] for c in C]
for n,c in zip(N,C): print(n,[(x['rid'],len(x['prompt_ids']),x['full']) for x in c]);assert len(c)==4 and all(len(x['gen'])==T for x in c)
O={f'pr380_q35_{i}':dict(model=MODEL,T=T,draws=8,rows=[dict(c[i],cls=n,seed=100+4*i+k) for k,(n,c) in enumerate(zip(N,C))]) for i in range(4)};O['pr380_q35_s']=dict(O['pr380_q35_0'],rows=O['pr380_q35_0']['rows'][3:])
assert len({r['rid'] for i in range(4) for r in O[f'pr380_q35_{i}']['rows']})==16
if 'dry' not in sys.argv:
    for n,o in O.items(): json.dump(o,open(S+n+'.json','x'))
print('would write' if 'dry' in sys.argv else 'written',list(O))
