"""PI interim (descriptive): accuracy / cap of KV-only, state-only and KV+state combo arms on common items, by fp-length bin.
Reads Slurm raw98g (R K K2 S5 Sb + Slurm combo shards) and the gs15 copies in results/gs15raw."""
import sys, json, os, glob, collections
X = '/SSD/actquant_rloop/work/rloop/experiments'
sys.path[:0] = [f'{X}/E-0068/code', f'{X}/E-0074/code', f'{X}/E-0087/code']
import finalize87 as F
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(os.environ.get('M4B', '/SSD/huggingface/Qwen/Qwen3.5-4B'))
G = '/SSD/actquant_rloop/work/rloop/experiments/E-0100/results/gs15raw'; R = '/SSD/actquant_rloop/E-0100/raw98g'
FP = {}
for l in open(f'{X}/E-0097/results/outputs.jsonl'):
    z = json.loads(l)
    if z['group'] == 'T/fp': FP[z['id']] = z['n_tokens']
rows = collections.defaultdict(dict)
def add(a, fn):
    for l in open(fn):
        try: r = json.loads(l)
        except Exception: continue
        rows[a][r['id']] = (int(F.score(r, 32768, tok)['correct']), int(r.get('hit_cap', 0)), r['n_tokens'])
for a in ['R', 'K', 'K2', 'S5', 'Sb']:
    for p in ('e90', 'new200'):
        if os.path.exists(f'{R}/{a}_{p}.jsonl'): add(a, f'{R}/{a}_{p}.jsonl')
for fn in sorted(glob.glob(f'{R}/K[23]S*_*.jsonl')) + sorted(glob.glob(f'{G}/K[23]S*_*.jsonl')): add(os.path.basename(fn).split('_')[0], fn)
for fn in sorted(glob.glob(f'{G}/*_short200.jsonl')): add(os.path.basename(fn).split('_')[0] + '_short', fn)
binf = lambda n: '<4K' if n < 4096 else '4-8K' if n < 8192 else '8-16K' if n < 16384 else '16-32K' if n < 32768 else 'cap'
arms = ['R', 'K', 'K2', 'S5', 'Sb', 'K3S5', 'K3Sb', 'K2S5', 'K2Sb']
print('items per arm', {a: len(rows[a]) for a in arms})
def table(arms, title):
    com = set.intersection(*[set(rows[a]) for a in arms]) & set(FP)
    print(f'\n## {title}: {len(com)} common items; acc % / cap %')
    print('| bin | n | ' + ' | '.join(arms) + ' |'); print('|---' * (len(arms) + 2) + '|')
    for b in ['<4K', '4-8K', '8-16K', '16-32K', 'cap', 'all']:
        ids = [i for i in com if b == 'all' or binf(FP[i]) == b]
        if not ids: continue
        print(f'| {b} | {len(ids)} | ' + ' | '.join(f'{100*sum(rows[a][i][0] for i in ids)/len(ids):.0f} / {100*sum(rows[a][i][1] for i in ids)/len(ids):.0f}' for a in arms) + ' |')
table(['R', 'K', 'K2', 'S5', 'Sb', 'K3Sb', 'K2Sb'], 'KV x bf16 state (Sb)')
table(['R', 'K', 'K2', 'S5', 'K3S5', 'K2S5'], 'KV x GGA+PW state (S5)')
sa = [a for a in ['R_short', 'K_short', 'K2_short', 'S5_short', 'Sb_short'] if rows[a]]
com = set.intersection(*[set(rows[a]) for a in sa])
print(f'\n## short200 (MATH L1-2, engine98i): {len(com)} common items; by R own length')
for b in ['<4K', '4-8K', '8-16K', '16-32K', 'cap', 'all']:
    ids = [i for i in com if b == 'all' or binf(rows['R_short'][i][2]) == b]
    if ids: print(b, len(ids), ' '.join(f"{a}: {100*sum(rows[a][i][0] for i in ids)/len(ids):.0f}/{100*sum(rows[a][i][1] for i in ids)/len(ids):.0f}" for a in sa))
