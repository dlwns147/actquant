"""E-0053 item (4): do verdict (HELMET-200 test) question texts occur in the TRAIN split that demonstrations are drawn from?
Counts, per task, distinct verdict questions (results/class_map.jsonl -> rebuilt items) whose text equals a train text, and
the training texts left after removing them (a content-free / calibration context can be built from those only).
    python3 <this>"""
import json, os, collections
from datasets import load_from_disk
E = '/SSD/actquant_rloop/work/rloop/experiments/E-0053'; H = '/SSD/actquant_rloop/E-0053/HELMET/hf_offline'
SRC = {'icl_trec_coarse': ('CogComp__trec', 'train', 'text', 'test'), 'icl_trec_fine': ('CogComp__trec', 'train', 'text', 'test'),
       'icl_banking77': ('PolyAI__banking77', 'train', 'text', 'test'), 'icl_clinic150': ('clinc__clinc_oos__plus', 'train', 'text', 'validation')}
out = {}
for task, (d, tr, f, te) in SRC.items():
    ds = load_from_disk(os.path.join(H, d))
    train = [x.strip() for x in ds[tr][f]]; test = [x.strip() for x in ds[te][f]]
    trs = set(train)
    out[task] = dict(n_train=len(train), n_test_split=len(test), test_split_in_train=sum(t in trs for t in set(test)))
print(json.dumps(out, indent=1))
json.dump(out, open(f'{E}/results/overlap.json', 'w'), indent=1)
