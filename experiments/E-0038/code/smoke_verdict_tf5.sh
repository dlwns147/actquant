#!/bin/bash
# E-0038 verdict-stage smoke (fix round 4, 12-09 exec_8): a DISTINCT lock (results/smoke/obj_tf5/known_answer/lock_A: dependency dep2,
# matched matv2_5) through run_verdict.sh scored_gs15 with the HELMET copy, 1 item per task (E0038_M=1: panel rank 0) x 6 tasks x 2
# configs -> results/smoke/verdict_tf5/<task>/{dependency_pick,matched_pick}.jsonl, provenance.json. Checks: mode scored_gs15, 6 x 2 rows,
# both arms saw the same prompt (input_sha256 equal per item) and it equals the 12-04 A100 dependency output's input_sha256 for the same
# cluster (same frozen-panel prompt); generated tokens > 0; the dep2 output text vs the 12-04 A100 / tf4.51 output (reported, not asserted).
set -euo pipefail
E=/SSD/actquant_rloop/work/rloop/experiments/E-0038; S=$E/results/smoke; O=$S/verdict_tf5
rm -rf $O
E0038_M=1 bash $E/code/run_verdict.sh $S/obj_tf5/known_answer/lock_A $O
python3 - $O $E/results/verdict <<'PY' | tee $S/verdict_tf5_check.json
import json, sys
o, old = sys.argv[1:]; T = ['json_kv', 'kilt_nq', 'kilt_triviaqa', 'kilt_hotpotqa', 'icl_banking77', 'icl_clinic150']
pv = json.load(open(f'{o}/provenance.json')); rows = []; ok = pv['mode'] == 'scored_gs15' and not pv['identical_picks']
for t in T:
    d = [json.loads(x) for x in open(f'{o}/{t}/dependency_pick.jsonl')]; m = [json.loads(x) for x in open(f'{o}/{t}/matched_pick.jsonl')]
    ref = {json.loads(x)['cluster']: json.loads(x) for x in open(f'{old}/{t}/dependency_pick.jsonl')}
    ok &= len(d) == 1 and len(m) == 1; d, m = d[0], m[0]; r = ref[d['cluster']]
    same = d['cluster'] == m['cluster'] and d['input_sha256'] == m['input_sha256'] == r['input_sha256']
    ok &= same and d['generated_tokens'] > 0 and m['generated_tokens'] > 0
    rows.append(dict(task=t, cluster=d['cluster'], prompt_match=same, context_tokens=d['context_tokens'], answer=d['answer'],
                     dep=dict(score=d['score'], out=d['output'], ntok=d['generated_tokens'], top2=d['top20_logits'][:2], top_id=d['top20_ids'][0]),
                     mat=dict(score=m['score'], out=m['output'], ntok=m['generated_tokens'], top2=m['top20_logits'][:2], top_id=m['top20_ids'][0]),
                     dep_a100=dict(score=r['score'], out=r['output'], ntok=r['generated_tokens'], top2=r['top20_logits'][:2], top_id=r['top20_ids'][0]),
                     dep_text_equal_a100=d['output'] == r['output']))
print(json.dumps(dict(provenance=pv, rows=rows, pass_=bool(ok)), indent=1)); sys.exit(0 if ok else 1)
PY
