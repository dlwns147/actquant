"""Same-input reference rows (issue 2): E-0137 worker rerun (acc137ref, 2 items x seed 0, cap 16384) vs the E-0128 p12 rows (acc12 D93 / G93, same plans, same items, seed 0). usage (gs15, cwd E-0132): python3 ref_compare.py <out.json>"""
import json, sys
def L(f): return {(r['id'], r['k']): r for r in map(json.loads, open(f))}
out = []
for arm, new, old, sb in (('D93', 'D93ref', 'D93', 20004192), ('G93', 'G93ref', 'G93', 19998304)):
    N, O, NP, OP = L(f'acc137ref/pu_{new}.jsonl'), L(f'acc12/pu_{old}.jsonl'), L(f'acc137ref/{new}_pm.jsonl'), L(f'acc12/{old}_pm.jsonl')
    for key in sorted(N):
        a, b, ap, bp = N[key], O[key], NP[key], OP[key]; g1, g2 = ap.get('gen_ids') or [], bp.get('gen_ids') or []; m = 0
        while m < min(len(g1), len(g2)) and g1[m] == g2[m]: m += 1
        meta = lambda p: {k: p.get(k) for k in ('kv', 's32', 'fq', 'engine', 'ran_on', 'finish', 'prompt_len', 'cap', 'M', 'T')}
        out.append(dict(arm=arm, id=key[0], k=key[1], gold=ap.get('gold'), n_in=(a['n_in'], b['n_in']), n_gen=(a['n_gen'], b['n_gen']), value=(a['value'], b['value']), hit_cap=(a['hit_cap'], b['hit_cap']), same_tokens=g1 == g2, common_prefix_tokens=m,
                        answer_tail_new=(ap.get('text') or '')[-60:], answer_tail_old=(bp.get('text') or '')[-60:], state_bytes_arg=sb, meta_new=meta(ap), meta_old=meta(bp)))
json.dump(out, open(sys.argv[1], 'w'), indent=1); print(len(out))
