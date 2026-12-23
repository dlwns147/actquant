"""pre193.py OUT.jsonl T0: tokens equal to the recorded S7/KV3 run up to the first switch (cached length T0)?"""
import json,sys
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0193/';ref={r['rid']:r['gen'] for r in map(json.loads,open(D+'specs/ref.jsonl'))};T0=int(sys.argv[2]);F=[]
P={x['rid']:len(x['prompt_ids']) for x in json.load(open(D+'specs/open.json'))['rows']}
for r in map(json.loads,open(sys.argv[1])):
    a,b=r['gen'],ref[r['rid']];n=next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)));F.append((P[r['rid']]+n-T0,n==len(a)))
print(len(F),'rows; first difference minus switch point: min',min(F)[0],'median',sorted(F)[len(F)//2][0],'| rows differing before the switch',sum(d<0 and not e for d,e in F),'| never differ',sum(e for _,e in F))
