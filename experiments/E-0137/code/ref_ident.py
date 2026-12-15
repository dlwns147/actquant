"""Run-time identity of one reference run (launch_3 issue 1). usage (gs15 aqrl_main, env128a, cwd E-0132):
  python3 ref_ident.py pre  <TAG> <items.json> <model dir> <out.json>             # BEFORE the worker starts: prompt token-id sha256 per item (run131.py builder + the tokenizer of the model dir the worker loads) + checkpoint identity read now
  python3 ref_ident.py post <TAG> <out.json> <pm.jsonl> <worker log>              # AFTER the worker ended: checkpoint identity re-read (must equal the pre one), rows' prompt_len == n_in, engine-config line (model / dtype / revision) of the run's own log
launch_4 issue 2: checkpoint identity = content sha256 of EVERY file of the checkpoint folder incl. every weight shard (ckpt_ident.py, cached by path+size+mtime_ns); the PRIMARY input hash is the one the worker logged per row
(idwrap131.py: ids submitted to the engine == engine echo); the separately tokenized hash of 'pre' is only a cross-check."""
import json, sys, os, re, hashlib
sha = lambda f: hashlib.sha256(open(f, 'rb').read()).hexdigest()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ckpt_ident import ckpt
mode, tag = sys.argv[1], sys.argv[2]
if mode == 'pre':
    items, model, out = sys.argv[3:6]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model); rec = dict(tag=tag, items_file=items, items_file_sha256=sha(items), checkpoint=ckpt(model), prompts={})
    for x in json.load(open(items)):
        ids = tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
        rec['prompts'][x['id']] = dict(n_in=len(ids), input_ids_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(), head=ids[:8])
    import time; rec['pre_time'] = int(time.time()); json.dump(rec, open(out, 'w'), indent=1); print('pre ok', tag, {k: v['n_in'] for k, v in rec['prompts'].items()})
else:
    out, pm, log = sys.argv[3:6]; rec = json.load(open(out)); post = ckpt(rec['checkpoint']['path']); rec['checkpoint_unchanged_after_run'] = post == rec['checkpoint']
    t = open(log, errors='replace').read(); m = re.search(r'Initializing a V1 LLM engine \(v([\d.]+)\) with config: (.*)', t); cfg = m.group(2) if m else ''
    g = lambda k: ((re.search(k + r'=([^,\s]+)', cfg) or [None, None])[1] or '').strip("'\"") or None
    rec['runtime'] = dict(log=log, engine_line_found=bool(m), vllm=m.group(1) if m else None, model_arg=g('model'), dtype=g('dtype'), kv_cache_dtype=g('kv_cache_dtype'), revision=g('revision'), quantization=g('quantization'))
    rows = [json.loads(l) for l in open(pm)]; rec['rows'] = {f"{r['id']}|{r['k']}": dict(prompt_len=r['prompt_len'], n_gen=r.get('n_gen'), input_ids_sha256=r.get('input_ids_sha256'), input_ids_echo_sha256=r.get('input_ids_echo_sha256'), ckpt_weights_digest=r.get('ckpt_weights_digest'), ckpt_digest=r.get('ckpt_digest')) for r in rows}
    sc = json.load(open(os.path.join(os.path.dirname(pm), f'{tag}_ident.json'))); rec['worker_sidecar'] = dict(file=os.path.join(os.path.dirname(pm), f'{tag}_ident.json'), wrapper_sha256=sc['wrapper_sha256'], run131_sha256=sc['run131_sha256'], checkpoint_same_as_pre=sc['checkpoint'] == rec['checkpoint'], checkpoint_unchanged_after_run=sc.get('checkpoint_unchanged_after_run'))
    rec['prompt_len_matches_runtime_ids'] = all(r['prompt_len'] == rec['prompts'][r['id']]['n_in'] for r in rows) and len(rows) == len(rec['prompts'])
    rec['worker_hash_present_all_rows'] = all(r.get('input_ids_sha256') and r.get('input_ids_sha256') == r.get('input_ids_echo_sha256') for r in rows) and len(rows) == len(rec['prompts'])
    rec['worker_hash_equals_pretokenized'] = all(r.get('input_ids_sha256') == rec['prompts'][r['id']]['input_ids_sha256'] for r in rows)
    rec['rows_ckpt_digest_equals_ident'] = all(r.get('ckpt_digest') == rec['checkpoint']['ckpt_digest'] and r.get('ckpt_weights_digest') == rec['checkpoint']['weights_digest'] for r in rows)
    json.dump(rec, open(out, 'w'), indent=1); print('post ok', tag, rec['checkpoint_unchanged_after_run'], rec['prompt_len_matches_runtime_ids'], rec['worker_hash_present_all_rows'], rec['worker_hash_equals_pretokenized'], rec['rows_ckpt_digest_equals_ident'], rec['worker_sidecar']['checkpoint_same_as_pre'], rec['runtime'])
