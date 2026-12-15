"""Reference-pair inputs (launch_2 issue 1): per side (E-0137 worker rerun / E-0128 p12 original) and arm record the input token-id sha256 (regenerated with the exact prompt builder + tokenizer of run131.py:
tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids; the p12 side stored no input hash, so
its ids are REGENERATED here from the same items file (fresh120_p12.json) and the same tokenizer dir), the checkpoint identity (resolved path, config.json / safetensors index / tokenizer / chat-template sha256, shard sizes+mtimes)
and the runtime dtypes read from each run's own vLLM engine-config log line. usage (gs15 aqrl_main, env128a, cwd E-0132): python3 ref_inputs.py <out.json>"""
import json, sys, os, re, hashlib
from transformers import AutoTokenizer
MODEL = '/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'; R = os.path.realpath(MODEL)
sha = lambda f: hashlib.sha256(open(f, 'rb').read()).hexdigest()
ck = dict(path=MODEL, realpath=R, config_json=sha(f'{R}/config.json'), safetensors_index=sha(f'{R}/model.safetensors.index.json'), tokenizer_json=sha(f'{R}/tokenizer.json'), chat_template=sha(f'{R}/chat_template.jinja'),
          shards={f: dict(bytes=os.path.getsize(f'{R}/{f}'), mtime=int(os.path.getmtime(f'{R}/{f}'))) for f in sorted(os.listdir(R)) if f.endswith('.safetensors')}, e98_export=open(f'{R}/e98_export.json').read())
tok = AutoTokenizer.from_pretrained(MODEL)
def ids_of(x): return tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
def runtime(log):
    t = open(log, errors='replace').read(); m = re.search(r'Initializing a V1 LLM engine \(v([\d.]+)\) with config: (.*)', t); cfg = m.group(2) if m else ''
    g = lambda k: ((re.search(k + r'=([^,\s]+)', cfg) or [None, None])[1] or '').strip("'\"") or None
    return dict(log=log, vllm=m.group(1) if m else None, model_arg=g('model'), dtype=g('dtype'), kv_cache_dtype=g('kv_cache_dtype'), revision=g('revision'), quantization=g('quantization'), max_seq_len=g('max_seq_len'),
                mamba_ssm_cache_dtype_in_log=bool(re.search('mamba_ssm_cache_dtype', t)), engine_line_found=bool(m))
side = {'new': ('items/e137_ref2.json', 'logs137/acc_{t}ref.log', 'acc137ref/{t}ref_pm.jsonl'), 'old': ('items/fresh120_p12.json', 'logs12/p12acc_{t}.log', 'acc12/{t}_pm.jsonl')}
out = dict(checkpoint=ck, run131_py_sha256=sha('code/run131.py'), run131_py_mtime=int(os.path.getmtime('code/run131.py')), note='run131.py hard-codes LLM(dtype=bfloat16, mamba_ssm_cache_dtype=float32, attention_backend=TRITON_ATTN) for both sides; p12acc.sh and e137acc.sh both call it', pairs=[])
ref_ids = [x['id'] for x in json.load(open('items/e137_ref2.json'))]
for arm in ('D93', 'G93'):
    for sd, (items, log, pm) in side.items():
        its = {x['id']: x for x in json.load(open(items))}; pmf = {}
        for l in open(pm.format(t=arm)):
            r = json.loads(l); pmf[(r['id'], r['k'])] = r
        for i in ref_ids:
            ids = ids_of(its[i]); r = pmf[(i, 0)]
            out['pairs'].append(dict(arm=arm, side=sd, id=i, k=0, n_in=len(ids), input_ids_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(), input_ids_head=ids[:8], pm_prompt_len=r['prompt_len'], runtime=runtime(log.format(t=arm)),
                                     ids_source='regenerated from items file + tokenizer dir (same builder as run131.py:114)'))
json.dump(out, open(sys.argv[1], 'w'), indent=1); print(len(out['pairs']), 'pairs')
