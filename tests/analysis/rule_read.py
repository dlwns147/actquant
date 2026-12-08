# 12-01 read of the RULE-INDUCTION ORACLE PROBE (rules in PROJECT.md 12-01, Codex R3 agreed registration).
import json, numpy as np
R = {}
for x in map(json.loads, open('save/rule/Qwen3-8B.jsonl')): R[(x['tag'], x['gen'], x['L'], x['seed'])] = x
rng = np.random.default_rng(0); SEEDS = (1000, 1001); NB = 10000
def ep(tag, g, L, sd, key):   # per-episode mean of a record field
    r = R[(tag, g, L, sd)]['recs']; n = max(x['ep'] for x in r) + 1
    return np.array([np.mean([x[key] for x in r if x['ep'] == e]) for e in range(n)])
for L in (16384, 4096):
    print(f'===== L {L}' + (' (PRIMARY)' if L == 16384 else ' (secondary, no rescue)'))
    for g in ('symbolic', 'semantic'):
        if not all((t, g, L, s) in R for t in ('fp16', 'fp16_shuf') for s in SEEDS): print(g, 'incomplete'); continue
        fa = np.mean([ep('fp16', g, L, s, 'acc_oracle').mean() for s in SEEDS]); ma = np.mean([ep('fp16', g, L, s, 'maj_acc').mean() for s in SEEDS]); sa = np.mean([ep('fp16_shuf', g, L, s, 'acc_oracle').mean() for s in SEEDS])
        gain = fa - ma; valid = gain >= 0.20 and (fa - sa) >= 0.5 * gain
        print(f'  {g}: FP16 acc {fa:.3f} majority baseline {ma:.3f} shuffled {sa:.3f} -> gain {gain:+.3f}, shuffle removes {(fa - sa) / gain if gain else float("nan"):.2f} -> {"VALID" if valid else "INVALID instrument"}')
        for B, s0, hy in (('5.155', 's0le:3', 'icswap:1'), ('5.762', 's0le:6', 'icswap:5')):
            if not all((t, g, L, s) in R for t in (s0, hy) for s in SEEDS): print(f'    {B} incomplete'); continue
            dS = {s: ep(hy, g, L, s, 'S') - ep(s0, g, L, s, 'S') for s in SEEDS}; dR = {s: ep(hy, g, L, s, 'regret') - ep(s0, g, L, s, 'regret') for s in SEEDS}
            d = np.mean([dS[s].mean() for s in SEEDS]); bs = np.array([np.mean([dS[s][rng.integers(0, len(dS[s]), len(dS[s]))].mean() for s in SEEDS]) for _ in range(NB)])
            p = float((bs >= 0).mean()); dr = np.mean([dR[s].mean() for s in SEEDS])
            lvl = {t: np.mean([R[(t, g, L, s)][k] for s in SEEDS]) for t in (s0, hy) for k in ('S',)}
            print(f'    {B}: S s0le {np.mean([R[(s0, g, L, s)]["S"] for s in SEEDS]):.4f} hybrid {np.mean([R[(hy, g, L, s)]["S"] for s in SEEDS]):.4f} | dS {d:+.4f} (seed {dS[SEEDS[0]].mean():+.4f} / {dS[SEEDS[1]].mean():+.4f}) one-sided p {p:.4f} | d regret {dr:+.4f} | acc s0le {np.mean([R[(s0, g, L, s)]["acc"] for s in SEEDS]):.3f} hyb {np.mean([R[(hy, g, L, s)]["acc"] for s in SEEDS]):.3f} | valid {np.mean([R[(s0, g, L, s)]["valid"] for s in SEEDS]):.3f}/{np.mean([R[(hy, g, L, s)]["valid"] for s in SEEDS]):.3f}')
