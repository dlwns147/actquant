set -e; export PYTHONPATH=; for p in /usr/bin/python3 python; do $p -c "import sys,importlib.util as u;print(sys.executable,{k:bool(u.find_spec(k)) for k in (\"datasets\",\"transformers\",\"torch\",\"pyarrow\",\"pandas\")})"; done
export HF_HOME=/SSD/huggingface HF_DATASETS_CACHE=/tmp/hfds; mkdir -p /tmp/hfds; cp -r /SSD/huggingface/datasets/wikitext /tmp/hfds/
/usr/bin/python3 - <<'P'
import torch, time, os
from transformers import AutoTokenizer, AutoModelForCausalLM
M='/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'
c=torch.load('/SSD/actquant_rloop/E-0128/p52/calib152.pt',weights_only=False); print('calib ok',type(c))
from datasets import load_dataset
t="\n\n".join(x for x in load_dataset("wikitext","wikitext-2-raw-v1",split="train")["text"] if x.strip()); print('wikitext ok',len(t))
tok=AutoTokenizer.from_pretrained(M); ids=tok(t[:20000],return_tensors='pt').input_ids[:,:2048].cuda()
m=AutoModelForCausalLM.from_pretrained(M,dtype=torch.bfloat16).cuda().eval(); s=time.time()
with torch.no_grad(): l=m(ids,labels=ids).loss
print('forward ok loss',float(l),'s',round(time.time()-s,2),torch.cuda.get_device_name(),round(torch.cuda.max_memory_allocated()/2**30,1),'GiB')
P
ls /SSD/actquant_rloop/E-0138/code/calib138.py /SSD/actquant_rloop/work/rloop/experiments/E-0153/results/p3_lock.json && echo SMOKE_ALL_OK
