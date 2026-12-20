import json
def L(f,arm,task,seed): return {r['id']:r for r in map(json.loads,open(f)) if r['arm']==arm and r['task']==task and r['seed']==seed}
for task in ('math','zebra'):
  for s in (172001,172002):
    a=L('/SSD/actquant_rloop/E-0181/f5/scored.jsonl','quad',task,s); b=L('/SSD/actquant_rloop/E-0178/conf/scored.jsonl','hx',task,s)
    c=[i for i in a if i in b]; same=sum(a[i]['text']==b[i]['text'] for i in c); print(task,s,len(c),'text identical',same)
