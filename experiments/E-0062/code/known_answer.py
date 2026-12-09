"""E-0062 known-answer contrast for finalize.py (CPU): synthetic raw rows for two E-0022 configs on json_kv with known gs15 scores
(knap7: 60 of 100 correct; band_5.155_00: 40 of 100), checked against the real stored A100 rows of the same items:
  - acc_gs15 must be exactly 0.60 / 0.40 (gs15 minus A100 difference = 0.60 - stored A100 accuracy, computed independently here);
  - Kendall tau-b: identical ranking -> +1, reversed -> -1, tie handling on a known case.
  python3 known_answer.py <scratch dir>"""
import json, os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import finalize as FZ
d = sys.argv[1]; raw = f'{d}/raw'; res = f'{d}/res'; os.makedirs(raw, exist_ok=True)
want = {'knap7': 60, 'band_5.155_00': 40}; a100 = {}
for c, nc in want.items():
    st = [json.loads(x) for x in open(f'{FZ.E22}/{c}.jsonl') if json.loads(x)['task'] == 'json_kv']
    a100[c] = sum(r['score'] for r in st) / len(st)
    with open(f'{raw}/{c}.jsonl', 'w') as f:
        for i, r in enumerate(st):
            s = 1.0 if i < nc else 0.0
            f.write(json.dumps(dict(cfg=c, task='json_kv', cluster=r['cluster'], score=s, output=r['output'] if s == r['score'] else 'X', parsed_output='X',
                                    answer=r['answer'], generated_tokens=5, hit_max=False, context_tokens=1, top20_ids=[0] * 20, top20_logits=[0.0] * 20,
                                    input_sha256_ok=True, sig={})) + '\n')
FZ.main(raw, res)
M = json.load(open(f'{res}/metrics.json'))
out = {}
for c, nc in want.items():
    m = M['per_cfg_task'][f'{c}|json_kv']
    out[c] = dict(acc_gs15=m['acc_gs15'], expected=nc / 100, a100=m['acc_a100_same_items'], a100_expected=a100[c],
                  diff=m['acc_gs15'] - m['acc_a100_same_items'], diff_expected=nc / 100 - a100[c])
taus = dict(identical=FZ.kendall_tau_b([1, 2, 3, 4], [10, 20, 30, 40]), reversed=FZ.kendall_tau_b([1, 2, 3, 4], [4, 3, 2, 1]),
            one_swap=FZ.kendall_tau_b([1, 2, 3, 4], [1, 3, 2, 4]))   # one discordant pair of 6: (5 - 1) / 6 = 0.6667
ok = all(abs(v['acc_gs15'] - v['expected']) < 1e-12 and abs(v['diff'] - v['diff_expected']) < 1e-12 for v in out.values()) \
    and taus['identical'] == 1 and taus['reversed'] == -1 and abs(taus['one_swap'] - 4 / 6) < 1e-12
print(json.dumps(dict(cases=out, taus=taus, ok=ok), indent=1))
sys.exit(0 if ok else 1)
