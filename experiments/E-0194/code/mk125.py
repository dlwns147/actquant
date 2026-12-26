"""mk125.py = mk122.py for windows 16 to 31; mk122.py (container, CPU): step 122: the first 16 windows of calib152's WikiText-2 train draw (seed 0, 32 starts), 2,561 tokens each: 256 'prompt' + 2,305 -> E-0191/specs/w125.json, for price103 with S = 512, HOR = 2048"""
import json,glob,sys,torch,pyarrow as pa
from transformers import AutoTokenizer
A='/SSD/actquant_rloop/';f=sys.argv[1:] or sorted(glob.glob('/SSD/huggingface/datasets/wikitext/wikitext-2-raw-v1/0.0.0/*/wikitext-train.arrow'));assert f;print(f);x=[t for q in f for t in pa.ipc.open_stream(q).read_all()['text'].to_pylist()]
T=AutoTokenizer.from_pretrained(A+'models/q35_4b_w4awqclipstd_bf16');i=T('\n\n'.join(t for t in x if t.strip()),return_tensors='pt').input_ids[0];s=torch.randint(0,len(i)-2048,(32,),generator=torch.Generator().manual_seed(0)).tolist();s=[min(a,len(i)-2561) for a in s[16:32]];print('tokens',len(i),'starts',s[:4],repr(T.decode(i[s[0]:s[0]+30])))
json.dump(dict(plan='HX1017',rows=[dict(rid=f'w{k:02d}',group=f'w{k:02d}',prompt_ids=i[a:a+256].tolist(),hist=i[a+256:a+2561].tolist(),meta=dict(task='wiki',start=a)) for k,a in enumerate(s,16)]),open(A+'E-0191/specs/w125.json','w'))
