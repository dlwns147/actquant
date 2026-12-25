"""mk97.py end|force ARM...(Ra K56 F16; = mk93.py): end = 546 puzzles (step 97), force = 200 maths (step 97m) (container): step 93 specs (= mk88.py / mk91d.py on the 746 items). end: texts of n93_ARM that ended inside the thinking: end token -> </think>, then free to 8,192 -> n93_ARM_e.json. force: texts still thinking at 7,392 -> </think> + opened answer -> n93_ARM_d{i}.json"""
import sys
KQ=['0%d'%i for i in range(7)] if sys.argv[1]=='end' else ['m0','m1','m2','m3']
s=open('/SSD/actquant_rloop/work/rloop/experiments/E-0194/code/mk88.py').read();exec(s[s.index('import json'):s.index('def nat(')])
from transformers import AutoTokenizer
T=AutoTokenizer.from_pretrained(B+'models/q35_4b_w4awqclipstd_bf16');exec(s[s.index('def tail('):s.index('SP={')])
for a in sys.argv[2:]:
    S={};G={}
    for k in KQ: J=json.load(open(R+f'n97_{a}_{k}.json'));S.update({x['group']:x for x in J['rows']});G.update({r['group']:r for r in slim(E+f'n97_{a}_{k}.jsonl')})
    assert len(S)==len(G)==(546 if sys.argv[1]=='end' else 200),(a,len(S),len(G));J.pop('rows');o=[];f=sys.argv[1]=='force'
    for k in sorted(G):
        h=list(G[k]['gen']);x=json.loads(json.dumps(S[k]));assert G[k]['stopped'] or len(h)==8192==x['n_end'],(k,len(h))
        if not f:
            if not G[k]['stopped'] or TE in h: continue
            assert h[-1] in(248046,248044),h[-3:];h[-1]=TE;x.update(rid=k+'_'+a+'97e',hist=h,t_b=len(h),after='free')
        else:
            if len(h)<=T0 or TE in h[:T0]: continue
            z=x['meta']['task']=='zebra';h=h[:T0]+(tail(x['meta']) if z else X);x.update(rid=k+'@'+a,hist=h,t_b=len(h),n_end=T0+800 if z else len(h)+64,after='free',actions=[]);x['meta'].update(t0=T0,arm85=a)
        o.append(x)
    N=-(-len(o)//100) if f else min(1,len(o))
    for i in range(N): json.dump(dict(J,rows=o[i::N]),open(R+(f'n97_{a}_d{i}.json' if f else f'n97_{a}_e.json'),'w'))
    print(a,sys.argv[1],len(o),'texts in',N)
