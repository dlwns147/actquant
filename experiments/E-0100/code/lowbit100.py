"""PI descriptive analysis (12-12, user: KV 2/3 with state): per fp-length bin, cost per MB of (a) KV3 -> KV2 (K -> K2,
2 KB / token x mean total length) vs (b) state compression at KV3 / KV2 when the combo arms exist (K3S5, K3Sb, K2S5, K2Sb),
else at KV4 (R -> S5, R -> Sb). Paired item bootstrap 95% CI. Bytes: S5 frees 41.2 MB (50.33 - 9.09), Sb 25.17 MB."""
import sys, json, collections, os, random
X = '/SSD/actquant_rloop/work/rloop/experiments'
sys.path[:0] = [f'{X}/E-0068/code', f'{X}/E-0074/code', f'{X}/E-0087/code']
import finalize87 as F
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('/SSD/huggingface/Qwen/Qwen3.5-4B')
R = '/SSD/actquant_rloop/E-0100/raw98g'
FP = {}
for l in open(f'{X}/E-0097/results/outputs.jsonl'):
    z = json.loads(l)
    if z['group'] == 'T/fp': FP[z['id']] = z
def load(a):
    d = {}
    for p in ('e90', 'new200'):
        fn = f'{R}/{a}_{p}.jsonl'
        if not os.path.exists(fn): return None
        for l in open(fn):
            r = json.loads(l); d[r['id']] = int(F.score(r, 32768, tok)['correct'])
    return d if len(d) == 400 else None
arms = {a: load(a) for a in ['R', 'K', 'K2', 'Sb', 'S5', 'S', 'K3S5', 'K3Sb', 'K2S5', 'K2Sb']}
arms = {a: v for a, v in arms.items() if v}
print('arms', {a: round(sum(v.values()) / 400, 3) for a, v in arms.items()})
MB = {'S5': 41.24, 'Sb': 25.17}
binf = lambda n: '<4K' if n < 4096 else '4-8K' if n < 8192 else '8-16K' if n < 16384 else '16-32K' if n < 32768 else 'cap'
ids = sorted(arms['R'])
by = collections.defaultdict(list)
for i in ids: by[binf(FP[i]['n_tokens'])].append(i)
tot = {i: FP[i].get('prompt_len', 0) + FP[i]['n_tokens'] for i in ids}
def boot(L, f, B=4000):
    rng = random.Random(0); v = []
    for _ in range(B):
        s = [L[rng.randrange(len(L))] for _ in L]; v.append(f(s))
    v.sort(); return v[int(.025 * B)], v[int(.975 * B)]
pairs = [('K', 'K2', 'S5', 'K3S5'), ('K', 'K2', 'Sb', 'K3Sb')]
for kv_hi, kv_lo, st, combo in pairs:
    base = combo if combo in arms else None
    for b in ['<4K', '4-8K', '8-16K', '16-32K', 'cap']:
        L = by[b]
        if not L: continue
        mbk = lambda s: 2048 * sum(tot[i] for i in s) / len(s) / 1e6
        ck = lambda s: 100 * sum(arms[kv_hi][i] - arms[kv_lo][i] for i in s) / len(s)
        if base: cs = lambda s: 100 * sum(arms[kv_hi][i] - arms[base][i] for i in s) / len(s)
        else: cs = lambda s: 100 * sum(arms['R'][i] - arms[st][i] for i in s) / len(s)
        d = lambda s: cs(s) / MB[st] - ck(s) / mbk(s)
        lo, hi = boot(L, d)
        print(f"{st} at {'KV3 ('+base+')' if base else 'KV4'} vs KV3->KV2 | {b} n {len(L)} | cost_state {cs(L):+.1f} pts / {MB[st]} MB | cost_KV {ck(L):+.1f} pts / {mbk(L):.1f} MB | d {d(L):+.3f} [{lo:+.3f}, {hi:+.3f}] pts/MB")
