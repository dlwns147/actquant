import sys; sys.argv=['x']
from transformers import AutoTokenizer
src=open('tests/retok_probe.py').read(); seg=src[src.index('def b2u():'):src.index('VIEWS = []')]
import torch
tok=AutoTokenizer.from_pretrained('/SSD/huggingface/Qwen/Qwen3-8B', use_fast=True)
exec(seg)
ids=tok('The Government Accountability Office reviewed the program in 2019 and found significant weaknesses.', add_special_tokens=False)['input_ids']
alt,n=retok(ids); print(n, ids[:10], alt[:10]); print(repr(tok.decode(ids)), repr(tok.decode(alt)), tok.decode(ids)==tok.decode(alt))
txt = open('utils/longbench_data/gov_report.jsonl').readline()
import json; d = json.loads(txt)['context'][:20000]
ids = tok(d, add_special_tokens=False)['input_ids'][:3584]; alt, n = retok(ids)
print('gov doc: pairs', len(ids)//2, 'altered', n, 'bytes equal', tok.decode(ids) == tok.decode(alt))
ex = [(tok.convert_ids_to_tokens(ids[i:i+2]), tok.convert_ids_to_tokens(alt[i:i+2])) for i in range(0, len(ids)-1, 2) if ids[i:i+2] != alt[i:i+2]][:6]
print(ex)
