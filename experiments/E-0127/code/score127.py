"""E-0127 p1 scorer = COPY of E-0121 score121.py = COPY of E-0118 score118.py with the tokenizer read from the W4 model dir (the same Qwen3.5 tokenizer; the Slurm assets' models/Qwen/Qwen3.5-4B is empty).
E-0118 p1 scorer = E-0111 score111b MATH path only (finalize87.score(row, 16384, tok), model 'hybrid'; a capped row = 0). Env: E-0098 env.sh, cwd $TF5.
  python score118.py <rows.jsonl>[,<rows.jsonl>...] --out per_unit.jsonl
-> per_unit rows: arm, M, id, idx, k, value, hit_cap, n_in, n_gen, preempted, feasible, Bb, evict_rounds, first_evict_step, ledger_peak, ok, src, ran_on."""
import json, sys
sys.path[:0] = ['/SSD/actquant_rloop/work/rloop/experiments/E-0087/code', '/SSD/actquant_rloop/work/rloop/experiments/E-0074/code',
                '/SSD/actquant_rloop/work/rloop/experiments/E-0068/code']
import finalize87 as F
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16')
out = sys.argv[sys.argv.index('--out') + 1]; n = 0
with open(out, 'w') as f:
    for fn in sys.argv[1].split(','):
        for l in open(fn):
            r = json.loads(l); r.setdefault('model', 'hybrid'); sc = F.score(r, 16384, tok); s = r.get('sim') or {}
            u = dict(arm=r['arm'], kv=r.get('kv'), state=r.get('state'), kvplan=r.get('kvplan'), M=r.get('M'), id=r['id'], idx=r['idx'], k=r.get('k', 0), value=float(sc['correct']), hit_cap=r['hit_cap'], n_in=r['n_in'],
                     n_gen=r['n_gen'], preempted=r.get('preempted', 0), feasible=s.get('feasible'), Bb=s.get('Bb'), evict_rounds=s.get('rounds'),
                     first_evict_step=s.get('first_evict_step'), ledger_peak=r.get("ledger_peak"), ok=s.get('ok'), src=fn, ran_on=r.get('ran_on'), t_done=r.get('t_done'), ladder_ptr=r.get('ladder_ptr'), n_kv_cuts=r.get('n_kv_cuts'), n_state_cuts=r.get('n_state_cuts'), cut_hit=r.get('cut_hit'), exhausted=r.get('exhausted'), first_cut_len=r.get('first_cut_len'))
            f.write(json.dumps(u) + '\n'); n += 1
print(f'[score118] {n} rows -> {out}')
