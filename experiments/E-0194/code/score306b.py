"""score306b.py (host): joins the 8 parts of ref306b, writes rows for box306.sh; thinking-OFF replies carry no </think> of their own (it stands in the prompt), so it is put before them (p154)"""
import json
B='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/';I=json.load(open(B+'tasks306/items_b.json'));Q={}
for k in range(8):
    for l in open(f'{B}b/ref306b_U{k}.jsonl'): q=json.loads(l);assert (q['id'],q['think']) not in Q;Q[q['id'],q['think']]=q
assert set(Q)=={(x['id'],x['think']) for x in I}
for t in(0,1):
    R=[Q[x['id'],t] for x in I if x['think']==t]
    if not t: R=[dict(q,text='</think>'+q['text']) for q in R]
    with open(f'{B}b/ref306b_T{t}.jsonl','x') as f: f.writelines(json.dumps(q)+'\n' for q in R)
    with open(f'/login-scratch/claude-9112/s/745504671245/scratchpad/s306/rowsb{t}.jsonl','w') as f: f.writelines(json.dumps({k:v for k,v in q.items() if k not in('prompt_ids','gen')})+'\n' for q in R)
    print(t,len(R))
