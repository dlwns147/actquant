"""Same-input reference rows (issue 2): E-0137 worker rerun (acc137ref, 2 items x seed 0, cap 16384) vs the E-0128 p12 rows (acc12 D93 / G93, same plans, same items, seed 0). usage (gs15, cwd E-0132): python3 ref_compare.py <out.json> <ref_inputs.json>  (ref_inputs.py output: input token-id sha256, checkpoint identity, runtime dtypes per side)"""
import json, sys
def L(f): return {(r['id'], r['k']): r for r in map(json.loads, open(f))}
out = []; RI = json.load(open(sys.argv[2])); CK = RI['checkpoint']; bad = []
for arm, new, old, sb in (('D93', 'D93ref', 'D93', 20004192), ('G93', 'G93ref', 'G93', 19998304)):
    N, O, NP, OP = L(f'acc137ref/pu_{new}.jsonl'), L(f'acc12/pu_{old}.jsonl'), L(f'acc137ref/{new}_pm.jsonl'), L(f'acc12/{old}_pm.jsonl')
    for key in sorted(N):
        a, b, ap, bp = N[key], O[key], NP[key], OP[key]; g1, g2 = ap.get('gen_ids') or [], bp.get('gen_ids') or []; m = 0
        while m < min(len(g1), len(g2)) and g1[m] == g2[m]: m += 1
        meta = lambda p: {k: p.get(k) for k in ('kv', 's32', 'fq', 'engine', 'ran_on', 'finish', 'prompt_len', 'cap', 'M', 'T')}
        pr = {p['side']: p for p in RI['pairs'] if p['arm'] == arm and p['id'] == key[0] and p['k'] == key[1]}; pn, po = pr['new'], pr['old']; rn, ro = pn['runtime'], po['runtime']
        inp = dict(new_sha256=pn['input_ids_sha256'], old_sha256=po['input_ids_sha256'], same=pn['input_ids_sha256'] == po['input_ids_sha256'], n_in=(pn['n_in'], po['n_in']), prompt_len_in_rows=(ap.get('prompt_len'), bp.get('prompt_len')),
                   dtype=(rn['dtype'], ro['dtype']), kv_cache_dtype=(rn['kv_cache_dtype'], ro['kv_cache_dtype']), model_arg=(rn['model_arg'], ro['model_arg']), revision=(rn['revision'], ro['revision']), vllm=(rn['vllm'], ro['vllm']), engine_line_found=(rn['engine_line_found'], ro['engine_line_found']))
        okp = inp['same'] and pn['n_in'] == po['n_in'] == ap.get('prompt_len') == bp.get('prompt_len') and rn['dtype'] == ro['dtype'] == 'torch.bfloat16' and rn['model_arg'] == ro['model_arg'] == CK['path'] and rn['kv_cache_dtype'] == ro['kv_cache_dtype'] and rn['vllm'] == ro['vllm'] and rn['engine_line_found'] and ro['engine_line_found']
        if not okp: bad.append((arm, key))
        out.append(dict(inputs=inp, pair_inputs_ok=bool(okp), checkpoint_config_sha256=CK['config_json'], checkpoint_index_sha256=CK['safetensors_index'], arm=arm, id=key[0], k=key[1], gold=ap.get('gold'), n_in=(a['n_in'], b['n_in']), n_gen=(a['n_gen'], b['n_gen']), value=(a['value'], b['value']), hit_cap=(a['hit_cap'], b['hit_cap']), same_tokens=g1 == g2, common_prefix_tokens=m,
                        answer_tail_new=(ap.get('text') or '')[-60:], answer_tail_old=(bp.get('text') or '')[-60:], state_bytes_arg=sb, meta_new=meta(ap), meta_old=meta(bp)))
json.dump(dict(pairs=out, checkpoint=CK, run131_py_sha256=RI['run131_py_sha256'], run131_py_mtime=RI['run131_py_mtime'], inputs_all_ok=not bad, bad_pairs=bad), open(sys.argv[1], 'w'), indent=1); print(len(out), 'inputs_all_ok', not bad, bad); sys.exit(0 if not bad else 1)
