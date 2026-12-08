# 12-01 follow-up to the VERDICT POWER CHECK: where the knapsack's real ICL lead sits (per task), what the losing side outputs
# (valid label id? same wrong label as the other side?), and in RAG whether flips are answer-in-context misses.
import json, collections
T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'
S0 = f'save/awq_table/2611231600_Qwen3-8B_{T}_s0le/m_helmet200_a100'; KN = f'save/awq_table/2611101700_Qwen3-8B_{T}_finals/m_helmet200_a100'
def load(D, i, t): return {x['input_sha256']: x for x in map(json.loads, open(f'{D}/helmet_{i}_len16384/{t}.jsonl'))}
for b, kb, B in ((0, 1, '4.548'), (3, 7, '5.155'), (4, 9, '5.357'), (6, 13, '5.762')):
    print(f'== {B}')
    for t in ('icl_trec_coarse', 'icl_trec_fine', 'icl_banking77', 'icl_clinic150', 'kilt_nq', 'kilt_triviaqa', 'kilt_hotpotqa', 'kilt_popqa'):
        A, K = load(S0, b, t), load(KN, kb, t); ks = sorted(set(A) & set(K))
        sa = sum(A[k]['score'] for k in ks) / len(ks); sk = sum(K[k]['score'] for k in ks) / len(ks)
        ko = [k for k in ks if K[k]['score'] > A[k]['score'] + .5]; so = [k for k in ks if A[k]['score'] > K[k]['score'] + .5]
        bw = [k for k in ks if A[k]['score'] < .5 and K[k]['score'] < .5]
        same = sum(A[k]['parsed_output'].strip() == K[k]['parsed_output'].strip() for k in bw)
        if t.startswith('icl'):
            num = lambda s: s.strip().isdigit()
            lose = collections.Counter('label' if num(A[k]['parsed_output']) else 'nonlabel' for k in ko)
            ex = [(A[k]['parsed_output'].strip()[:12], K[k]['parsed_output'].strip()[:12]) for k in ko[:6]]
            print(f'  {t:16s} n{len(ks)} s0le {100*sa:5.1f} knap {100*sk:5.1f} | knap-only {len(ko):3d} (s0le output {dict(lose)}) s0le-only {len(so):3d} | both wrong {len(bw)} same wrong label {same} | ex s0le->knap {ex}')
        else:
            print(f'  {t:16s} n{len(ks)} s0le {100*sa:5.1f} knap {100*sk:5.1f} | knap-only {len(ko):3d} s0le-only {len(so):3d} | both wrong {len(bw)} same output {same} | ex {[(A[k]["parsed_output"].strip()[:25], K[k]["parsed_output"].strip()[:25]) for k in ko[:3]]}')
