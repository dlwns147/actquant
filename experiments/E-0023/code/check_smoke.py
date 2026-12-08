"""E-0023: check the one-item smoke output against the prereg's expected fields. Exit 0 = pass.
    python3 check_smoke.py <smoke_dir>"""
import json, math, sys, os
d = sys.argv[1]; p = os.path.join(d, 'grid344.jsonl')
rows = [json.loads(x) for x in open(p)]
need = ['cfg', 'task', 'cluster', 'score', 'parsed_output', 'output', 'gen_ids', 'generated_tokens', 'input_sha256', 'top20_ids', 'top20_logits', 'memory_bytes']
r = rows[0] if rows else {}
chk = {
    'one_row': len(rows) == 1,
    'fields_present': all(k in r for k in need),
    'cfg_task': r.get('cfg') == 'grid344' and r.get('task') == 'json_kv',
    'memory_5533326336': r.get('memory_bytes') == 5533326336,
    'gen_ids_count': len(r.get('gen_ids', [])) == r.get('generated_tokens', -1) > 0,
    'top20_shape': len(r.get('top20_ids', [])) == 20 and len(r.get('top20_logits', [])) == 20,
    'logits_finite_nonplaceholder': all(math.isfinite(v) for v in r.get('top20_logits', [float('nan')])) and len(set(r.get('top20_logits', []))) > 1,
    'first_token_is_argmax': bool(r.get('gen_ids')) and r['gen_ids'][0] == r['top20_ids'][0],
    'context_within_16384': 0 < r.get('context_tokens', 0) <= 16384,
}
out = dict(checks=chk, passed=all(chk.values()), row_summary={k: r.get(k) for k in ['cfg', 'task', 'cluster', 'score', 'parsed_output', 'generated_tokens', 'hit_max', 'context_tokens', 'memory_bytes', 'input_sha256']})
json.dump(out, open(os.path.join(d, 'smoke_check.json'), 'w'), indent=1); print(json.dumps(out), flush=True)
sys.exit(0 if out['passed'] else 1)
