import json,sys
def L(t): return {json.loads(l)['id']:json.loads(l) for l in open(f'/SSD/actquant_rloop/E-0132/test/{t}_pm.jsonl')}
a,b=L(sys.argv[1]),L(sys.argv[2])
for i in a:
    x,y=a[i]['gen_ids'],b[i]['gen_ids']; n=next((k for k in range(min(len(x),len(y))) if x[k]!=y[k]),None)
    print(i,'n_in',a[i]['n_in'],len(x),len(y),'first diff',n)
