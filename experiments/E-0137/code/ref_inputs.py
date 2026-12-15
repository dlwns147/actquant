"""Reference-pair inputs (launch_3 issue 1): collects the RUN-TIME identity files written by ref_ident.py around each of the four fresh reference runs (E-0132/refid137/<TAG>.json: prompt token-id sha256 per item computed
immediately before the worker started with the run131.py builder, checkpoint identity read at run time and re-read after the run, engine-config line of the run's own log) into one file; nothing is regenerated afterwards.
Sides: new = E-0137 worker e137acc.sh (tags D93ref / G93ref), old = UNMODIFIED E-0128 p12 worker p12acc.sh (tags REF137D / REF137G, ITEMS=e137_ref2.json). usage (gs15 aqrl_main, env128a, cwd E-0132): python3 ref_inputs.py <out.json>"""
import json, sys, os, hashlib
sha = lambda f: hashlib.sha256(open(f, 'rb').read()).hexdigest()
TAGS = {('D93', 'new'): 'D93ref', ('D93', 'old'): 'REF137D', ('G93', 'new'): 'G93ref', ('G93', 'old'): 'REF137G'}
out = dict(run131_py_sha256=sha('code/run131.py'), run131_py_mtime=int(os.path.getmtime('code/run131.py')), note='run131.py hard-codes LLM(dtype=bfloat16, mamba_ssm_cache_dtype=float32, attention_backend=TRITON_ATTN) for both sides; p12acc.sh and e137acc.sh both call it', pairs=[], idents={})
for (arm, sd), tag in TAGS.items():
    I = json.load(open(f'refid137/{tag}.json')); out['idents'][tag] = dict(checkpoint=I['checkpoint'], checkpoint_unchanged_after_run=I['checkpoint_unchanged_after_run'], runtime=I['runtime'], pre_time=I['pre_time'], items_file_sha256=I['items_file_sha256'], prompt_len_matches_runtime_ids=I['prompt_len_matches_runtime_ids'])
    for i, p in I['prompts'].items():
        out['pairs'].append(dict(arm=arm, side=sd, tag=tag, id=i, k=0, n_in=p['n_in'], input_ids_sha256=p['input_ids_sha256'], input_ids_head=p['head'], pm_prompt_len=I['rows'][f'{i}|0']['prompt_len'], runtime=I['runtime'], checkpoint=I['checkpoint'],
                                 checkpoint_unchanged_after_run=I['checkpoint_unchanged_after_run'], prompt_len_matches_runtime_ids=I['prompt_len_matches_runtime_ids'], ids_source='run-time: ref_ident.py pre, immediately before the worker started'))
json.dump(out, open(sys.argv[1], 'w'), indent=1); print(len(out['pairs']), 'pairs')
