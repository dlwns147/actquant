"""E-0094 p1 CPU part (items 1-3). cwd = search_tf5. Writes results/probes/p1_cpu.json and p1_cpu.md; candidate calibration prompts in results/calib_candidates.json."""
import itertools, json, os, random, sys
sys.path.insert(0, 'tests/rloop'); import e0013_frame as F
from datasets import load_dataset
from transformers import AutoTokenizer
R = '/SSD/actquant_rloop/work/rloop/experiments/E-0094/results'; GiB = 2 ** 30; L = 36; G = 128; LG = 16384; cfg = F.load_cfg()
tok = AutoTokenizer.from_pretrained('/SSD/huggingface/Qwen/Qwen3-8B'); SUF = '\nPlease reason step by step, and put your final answer within \\boxed{}.'
def plen(x): return len(tok(tok.apply_chat_template([{'role': 'user', 'content': x + SUF}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids)
key = lambda s: ' '.join(s.split())
m5 = [r['problem'] for r in load_dataset('HuggingFaceH4/MATH-500', split='test')]; m5k = {key(p) for p in m5}
pl5 = [plen(p) for p in m5]; P = -(-max(pl5) // 64) * 64
subs = ['algebra', 'counting_and_probability', 'geometry', 'intermediate_algebra', 'number_theory', 'prealgebra', 'precalculus']
pool = []
for s in subs:
    for r in load_dataset('EleutherAI/hendrycks_math', s, split='train'):
        if r['level'] in ('Level 3', 'Level 4', 'Level 5') and key(r['problem']) not in m5k: pool.append(dict(problem=r['problem'], subject=s, level=r['level']))
rng = random.Random(94094); cal = rng.sample(pool, 48)
for c in cal: c['prompt_tokens'] = plen(c['problem'])
json.dump(dict(seed=94094, pool=len(pool), items=cal), open(f'{R}/calib_candidates.json', 'w'), indent=1)
pc = [c['prompt_tokens'] for c in cal]
RES = P + LG; out = dict(P=P, reservation=RES, math500=dict(n=len(pl5), max=max(pl5), mean=sum(pl5) / len(pl5)), calib=dict(n=48, pool=len(pool), max=max(pc), mean=sum(pc) / 48,
     levels={l: sum(c['level'] == l for c in cal) for l in ('Level 3', 'Level 4', 'Level 5')}, overlap_with_math500=sum(key(c['problem']) in m5k for c in cal)))
# ---- item 2: byte cost table (formula of e0013_frame; KV bits at g128, no prune)
F.NTOK = RES
W = (2, 3, 4); KVB = (2, 3, 4, 8)
def wb(w): return sum(F.w_cost(cfg, lin, w) for lin in cfg['linear'])            # one layer, all 7 linears
def kvb(t, b): return F.kv_cost(cfg, t, b, G, 0)                                  # one layer, one K or V, per sequence at RES
const = F.const_bytes(cfg)
cost = dict(const=const, W={w: wb(w) for w in W}, K={b: kvb('k', b) for b in KVB}, V={b: kvb('v', b) for b in KVB})
def tot(w, k, v, B): return const + L * wb(w) + B * L * (kvb('k', k) + kvb('v', v))
def totmix(w, ks, vs, B): return const + L * wb(w) + B * sum(kvb('k', k) + kvb('v', v) for k, v in zip(ks, vs))
out['cost'] = cost
cheapest = dict(W=2, K=2, V=2); out['cheapest_bytes'] = {B: tot(2, 2, 2, B) for B in (1, 24)}
uni = {B: {f'W{w}K{k}V{v}': tot(w, k, v, B) for w in W for k in KVB for v in KVB} for B in (1, 24)}
out['uniform_bytes'] = uni
ref = {B: tot(4, 2, 2, B) for B in (1, 24)}
tiers = dict(T1=(1, 0.85 * ref[1]), T24b=(24, ref[24]), T24c=(24, 0.85 * ref[24])); out['tiers_formula'] = {t: dict(B=B, bytes=v, gib=v / GiB) for t, (B, v) in tiers.items()}
def wkv(w, k, v, B): return L * wb(w), B * L * (kvb('k', k) + kvb('v', v))
w4b = const + L * wb(4)
mixK = ([4, 2, 8, 4, 2, 4] * 6); mixV = ([2, 4, 2, 8, 4, 2] * 6)
out['mixed_bytes'] = {B: totmix(4, mixK, mixV, B) for B in (1, 24)}
def kvmem(n, b): F.NTOK = n; r = L * (kvb('k', b) + kvb('v', b)); F.NTOK = RES; return r
T = {}
for t, (B, cap) in tiers.items():
    d = dict(B=B, cap_bytes=cap, cap_gib=cap / GiB)
    fe = {n: v for n, v in uni[B].items() if v <= cap}; d['feasible_uniform_count'] = len(fe)
    sym = {n: v for n, v in fe.items() if n[n.index('K') + 1] == n[n.index('V') + 1]}   # K = V uniforms
    d['feasible_uniform_KeqV'] = {n: round(v / GiB, 4) for n, v in sorted(sym.items(), key=lambda x: -x[1])}
    # frozen arm-1 rule: highest memory that fits among K = V uniforms (the E-0089 uniform family), ties -> more W bits
    best = max(sym, key=lambda n: (sym[n], int(n[1]))) if sym else None; d['arm1_uniform'] = best and dict(name=best, gib=sym[best] / GiB, slack_mib=(cap - sym[best]) / 2**20)
    # trades relative to the arm-1 pick, per-layer mixes: m layers change W by one step, u layers change K and V together by one step (widths {2,4,8})
    STEP = {2: 4, 4: 8, 8: 8}; DOWN = {8: 4, 4: 2, 2: 2}
    def cfg_bytes(base, m, dw, u, dk):
        w, k = int(base[1]), int(base[base.index('K') + 1]); nw = L - m
        wbytes = nw * wb(w) + m * wb(w + dw); kvs = (L - u) * 2 * kvb('k', k) + u * 2 * kvb('k', (STEP if dk > 0 else DOWN)[k]); return const + wbytes + B * kvs
    if best:
        w0, k0 = int(best[1]), int(best[best.index('K') + 1])
        less = [(m, u) for m in range(1, L + 1) for u in range(1, L + 1) if w0 > 2 and k0 < 8 and cfg_bytes(best, m, -1, u, +1) <= cap]
        more = [(m, u) for m in range(1, L + 1) for u in range(1, L + 1) if w0 < 4 and k0 > 2 and cfg_bytes(best, m, +1, u, -1) <= cap]
        d['trade_less_W_more_KV'] = dict(example=max(less, key=lambda x: (x[1], x[0])) if less else None, desc=f'{best}: m layers W-1, u layers K=V up one step; (m,u)')
        d['trade_more_W_less_KV'] = dict(example=max(more, key=lambda x: (x[0], x[1])) if more else None, desc=f'{best}: m layers W+1, u layers K=V down one step; (m,u)')
        d['trade_both_directions'] = bool(less and more); d['trade_pairwise_exists'] = bool(less or more)
    d['cheapest_fits'] = out['cheapest_bytes'][B] <= cap; d['mixed_fits'] = out['mixed_bytes'][B] <= cap
    d['knapsack_grid_applicable'] = d['cheapest_fits']
    # arm 6 progressive (R24 only): W4, K=V=4 for the first s generated tokens, then 2; peak = w + B * max(kv4(P+s), kv2(P+LG))
    if B == 24:
        if w4b + B * kvmem(RES, 2) > cap: d['arm6'] = dict(status='infeasible (W4+KV2 at full reservation exceeds the tier)')
        else:
            s = 0
            while s + G <= LG and w4b + B * kvmem(P + s + G, 4) <= cap: s += G
            d['arm6'] = dict(s=s, status='same as static W4+KV4' if s >= LG else 'distinct', peak_gib=(w4b + B * max(kvmem(P + s, 4), kvmem(RES, 2))) / GiB)
    else: d['arm6'] = 'not applicable (R1)'
    T[t] = d
out['tiers'] = T
json.dump(out, open(f'{R}/probes/p1_cpu.json', 'w'), indent=1, default=str)
g = lambda x: f'{x / GiB:.4f}'
md = ['## 1. Prompt tokens (production template, thinking on, suffix as E-0089)', '', f"| set | n | max | mean | note |\n|---|---|---|---|---|", f"| MATH-500 | {out['math500']['n']} | {out['math500']['max']} | {out['math500']['mean']:.1f} | P = max rounded up to 64 = **{P}** |",
      f"| calibration candidates (MATH train, L3-5, pool {len(pool)}, seed 94094) | 48 | {max(pc)} | {sum(pc)/48:.1f} | levels {out['calib']['levels']}; overlap with MATH-500 (whitespace-normalized text) {out['calib']['overlap_with_math500']} |", '', f'Reservation = P + 16,384 = **{RES}** tokens. Candidate items: `results/calib_candidates.json` (the 48 are candidates; calib.json is frozen after the fp16 traces).', '',
      '## 2. Byte cost (project formula e0013_frame at n = reservation, g128, no pruning, one layer; 36 layers; constant = ' + f'{const} B)', '', '| part | width | bytes / layer (per sequence for K, V) | x 36 GiB (K, V: B = 1) |', '|---|---|---|---|']
for w in W: md.append(f'| W (7 linears) | {w} | {cost["W"][w]} | {g(36*cost["W"][w])} |')
for t, c in (('K', cost['K']), ('V', cost['V'])):
    for b in KVB: md.append(f'| {t} | {b}{" (conditional on E-0093 step 6)" if b == 3 else ""} | {c[b]} | {g(36*c[b])} |')
md += ['', f'Cheapest config (W2, K2, V2 every layer): B=1 {g(out["cheapest_bytes"][1])} GiB; B=24 {g(out["cheapest_bytes"][24])} GiB. Mixed config (W4, mixA K, V of accept93x_cfgs, no 3-bit): B=1 {g(out["mixed_bytes"][1])}; B=24 {g(out["mixed_bytes"][24])}.', '',
       '| uniform W,K,V (formula GiB) | B=1 | B=24 |', '|---|---|---|']
for n in uni[1]:
    if n[n.index('K') + 1] == n[n.index('V') + 1] or n in ('W4K4V2', 'W4K2V4', 'W4K8V2', 'W4K2V8'): md.append(f'| {n} | {g(uni[1][n])} | {g(uni[24][n])} |')
md += ['', '(all 48 W,K,V uniform combinations are in p1_cpu.json; K = V ones listed. 3-bit rows conditional.)', '', '## 3. Formula tiers', '', '| tier | B | cap GiB | feasible uniform (K=V) | arm-1 pick | slack MiB | trade less-W-more-KV (m layers W-1, u layers KV up) | trade more-W-less-KV (m W+1, u KV down) | both from arm-1 pick / pairwise exists | cheapest fits | knap/grid/short applicable | arm 6 |', '|---|---|---|---|---|---|---|---|---|---|---|---|']
for t, d in T.items():
    a1 = d['arm1_uniform']
    md.append(f"| {t} | {d['B']} | {d['cap_gib']:.4f} | {len(d['feasible_uniform_KeqV'])} ({', '.join(list(d['feasible_uniform_KeqV'])[:4])}...) | {a1 and a1['name']} | {a1 and round(a1['slack_mib'],1)} | {d.get('trade_less_W_more_KV', {}).get('example')} | {d.get('trade_more_W_less_KV', {}).get('example')} | {d.get('trade_both_directions')} / {d.get('trade_pairwise_exists')} | {d['cheapest_fits']} | {d['knapsack_grid_applicable']} | {d['arm6']} |")
open(f'{R}/probes/p1_cpu.md', 'w').write('\n'.join(md) + '\n'); print('\n'.join(md))
