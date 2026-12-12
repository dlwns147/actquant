"""PI interim read (12-12): KV arms R / K / K2 on engine98g, accuracy and cap by R's own output-length bin. Descriptive only."""
import sys, json, collections
X='/SSD/actquant_rloop/work/rloop/experiments'
sys.path[:0]=[f'{X}/E-0068/code', f'{X}/E-0074/code', f'{X}/E-0087/code']
import finalize87 as F
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained('/SSD/huggingface/Qwen/Qwen3.5-4B')
R='/SSD/actquant_rloop/E-0100/raw98g'
def load(a):
    d={}
    for p in ('e90','new200'):
        for l in open(f'{R}/{a}_{p}.jsonl'):
            r=json.loads(l); s=F.score(r,32768,tok); d[r['id']]=(int(s['correct']), int(r['hit_cap']), r['n_tokens'])
    return d
A={a:load(a) for a in sys.argv[1:] or ['R','K','K2']}
ids=sorted(A['R'])
b=lambda n: '<4K' if n<4096 else '4-8K' if n<8192 else '8-16K' if n<16384 else '16-32K' if n<32768 else 'cap'
for a in A: print(a,'n',len(A[a]),'acc %.3f cap %.3f medlen %d'%(sum(A[a][i][0] for i in ids)/len(ids), sum(A[a][i][1] for i in ids)/len(ids), sorted(A[a][i][2] for i in ids)[len(ids)//2]))
by=collections.defaultdict(list)
for i in ids: by[b(A['R'][i][2])].append(i)
for k in ['<4K','4-8K','8-16K','16-32K','cap']:
    L=by[k]
    if L: print(k,len(L),' '.join('%s %.3f'%(a,sum(A[a][i][0] for i in L)/len(L)) for a in A))
