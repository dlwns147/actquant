"""E-0089 pre-launch enumeration (prereg 'Tiers'): per tier, from the project cost table (tests/rloop/e0013_frame), under two readings of the
token count n of the formula: (A) the project formula as E-0062 / E-0085 (n = 16384 fixed) and (B) the prereg's 'Memory accounting' text
(n = 16K generated + prompt = 16384 + p, p = longest prompt among the 200 items rounded up to 128). Tiers: T_hi = W4+KV4, T_mid = W4+KV3
(both at the reading's n), T_lo = 5.155 GiB. Reports uniform candidates, minimum KV cost with weights fixed, arms 1-6 feasibility /
distinctness / pick / slack where they are defined without a GPU measurement, the stored knapsack / grid picks and their slack, and arm 6's switch s.
cwd = search_tf5. Writes results/picks/enum.json."""
import csv, json, os, sys
sys.path.insert(0, 'tests/rloop'); import e0013_frame as F
from transformers import AutoTokenizer
E = os.environ['E89']; X = '/SSD/actquant_rloop/work/rloop/experiments/'; cfg = F.load_cfg(); L = F.L; GiB = 2 ** 30; G = 128; LG = 16384
tok = AutoTokenizer.from_pretrained('/SSD/huggingface/Qwen/Qwen3-8B'); SUF = '\nPlease reason step by step, and put your final answer within \\boxed{}.'
pl = [len(tok(tok.apply_chat_template([{'role': 'user', 'content': x['problem'] + SUF}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids)
      for x in json.load(open(f'{E}/results/items/math.json'))]
p = -(-max(pl) // G) * G


def mem(a, n):
    F.NTOK = n; return F.memory(cfg, a)


def uni(w, kb, vb=None, kp=0, vp=0, g=128):
    vb = kb if vb is None else vb
    return dict(q=dict(w={l: [w] * L for l in cfg['linear']}, k=[[kb, g]] * L, v=[[vb, g]] * L), p=dict(k=[kp] * L, v=[vp] * L))


def wmem(w):          # weights + constant only
    return F.const_bytes(cfg) + sum(F.w_cost(cfg, lin, w) * L for lin in cfg['linear'])


KN = 'save/awq_table/2611101700_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_finals/archs.csv'
kn = {int(r['idx']): (r['budget'], json.loads(r['arch_json'])) for r in csv.DictReader(open(KN)) if int(r['idx']) % 2 == 1}
gr = {'5.155 (row 344)': json.load(open(X + 'E-0023/results/prep/cfg_grid344.json'))[0]['arch'], '5.762 (row 89)': json.load(open(X + 'E-0023/results/prep/cfg_grid89.json'))[0]['arch']}
sel = {(r['rule'], r['budget_string']): r for r in csv.DictReader(open(X + 'E-0021/results/selections.csv'))}
out = dict(prompt_tokens=dict(max=max(pl), mean=sum(pl) / len(pl), p_rounded=p), readings={})
for rd, n in (('A_n16384', LG), ('B_n16384+p', LG + p)):
    T = dict(T_hi=mem(uni(4, 4), n), T_mid=mem(uni(4, 3), n), T_lo=int(5.155 * GiB)); R = dict(n_tokens=n, tiers={})
    for t, b in T.items():
        d = dict(bytes=b, gib=b / GiB)
        cand = {f'w{w}kv{k}': mem(uni(w, k), n) for w in (4, 3) for k in (4, 3, 2)}
        fit = {k: v for k, v in cand.items() if v <= b}; best = max(fit, key=fit.get) if fit else None
        d['arm1_uniform'] = dict(candidates_gib={k: round(v / GiB, 4) for k, v in cand.items()}, pick=best, slack_bytes=b - fit[best] if best else None, status='ok' if best else 'infeasible')
        d['w4kv2'] = dict(bytes=mem(uni(4, 2), n), fits=mem(uni(4, 2), n) <= b, slack_bytes=b - mem(uni(4, 2), n))
        kvmin = {f'W{w}': dict(min_kv_no_prune_bytes=mem(uni(w, 2), n) - wmem(w), min_kv_prune64_bytes=mem(uni(w, 2, 2, 64, 64), n) - wmem(w), kv_room_bytes=b - wmem(w),
                               min_total_no_prune_gib=mem(uni(w, 2), n) / GiB, min_total_prune_gib=mem(uni(w, 2, 2, 64, 64), n) / GiB) for w in (4, 3, 2)}
        d['min_kv_cost_fixed_weights'] = kvmin
        w4 = mem(uni(4, 2), n) <= b; w3 = mem(uni(3, 2), n) <= b
        if mem(uni(4, 4), n) <= b and t == 'T_hi':
            a4 = dict(status='same as arm 1 (W4 fixed and every layer already at the top KV bits 4)')
        elif w4: a4 = dict(status='distinct (needs the per-layer K / V sensitivity ranking: a GPU measurement on the E-0062 calibration set)', weights='W4', kv_room_bytes=b - wmem(4))
        elif w3: a4 = dict(status='distinct (W3; needs the sensitivity ranking)', weights='W3')
        else: a4 = dict(status='infeasible (W3 + KV2 everywhere, no pruning in the arm space, exceeds the tier)', w3kv2_gib=mem(uni(3, 2), n) / GiB)
        d['arm4_layerwise_kv'] = a4
        kv = {'T_hi': 4, 'T_mid': 3, 'T_lo': 2}[t]
        if mem(uni(4, kv), n) <= b: a5 = dict(status='same as arm 1 (uniform W4 + KV%d fits: zero downgrades)' % kv)
        elif mem(uni(3, kv), n) <= b: a5 = dict(status='distinct (needs the weight sensitivity ranking)')
        else: a5 = dict(status='infeasible (every layer W3 + KV%d still exceeds the tier; the literal rule lowers W4 -> W3 only)' % kv, w3kv_gib=mem(uni(3, kv), n) / GiB)
        d['arm5_weight_first'] = a5
        w4b = wmem(4); kv4 = lambda m: mem(uni(4, 4), m) - w4b; kv2 = lambda m: mem(uni(4, 2), m) - w4b
        if w4b + kv2(p + LG) > b: a6 = dict(status='infeasible (s = 0: W4 + KV2(p+L) exceeds the tier)', w4kv2_peak_gib=(w4b + kv2(p + LG)) / GiB)
        else:
            s = 0
            while s + G <= LG and w4b + kv4(p + s + G) <= b: s += G
            peak = w4b + max(kv4(p + s), kv2(p + LG))
            a6 = dict(s=s, peak_bytes=peak, slack_bytes=b - peak, status='same as static W4+KV4 (s >= L, reused)' if s >= LG else f'distinct: switch KV4 -> KV2 after {s} generated tokens',
                      needs='engine support for the one-time re-quantization of the cache at s (not in engine85)')
        d['arm6_progressive'] = a6
        d['knapsack_stored_finals'] = {f'idx{i} ({bb} GiB)': dict(bytes=mem(a, n), slack_bytes=b - mem(a, n)) for i, (bb, a) in kn.items() if mem(a, n) <= b}
        d['grid_stored'] = {k: dict(bytes=mem(a, n), slack_bytes=b - mem(a, n)) for k, a in gr.items() if mem(a, n) <= b}
        R['tiers'][t] = d
    out['readings'][rd] = R
out['grid_hard_cap_rows_near_tiers'] = {k: dict(row=sel[('hard_cap', k)]['source_row'], arch_sha256=sel[('hard_cap', k)]['arch_sha256'][:16], repo_bytes=sel[('hard_cap', k)]['repo_bytes'], arch_on_this_machine=k == '5.155')
                                        for k in ('5.155', '6.166', '6.368')}
json.dump(out, open(f'{E}/results/picks/enum.json', 'w'), indent=1)
print('prompt tokens', out['prompt_tokens'])
for rd, R in out['readings'].items():
    print(f"\n== reading {rd} (n = {R['n_tokens']})")
    for t, d in R['tiers'].items():
        print(f" {t} {d['gib']:.4f} GiB | arm1 {d['arm1_uniform']['pick']} slack {d['arm1_uniform']['slack_bytes']} | W4+KV2 fits {d['w4kv2']['fits']} | arm4 {d['arm4_layerwise_kv']['status'][:60]} | arm5 {d['arm5_weight_first']['status'][:60]}")
        print(f"     arm6 {d['arm6_progressive']} \n     knap stored {d['knapsack_stored_finals']}\n     grid stored {d['grid_stored']}")
        print('     min KV (fixed W):', {w: (round(v['min_total_no_prune_gib'], 4), round(v['min_total_prune_gib'], 4)) for w, v in d['min_kv_cost_fixed_weights'].items()})
