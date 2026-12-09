"""E-0060 call 1: inventory of stored (engine-era A100) per-item outputs reachable from gs15 for the 6 registered configs
(FP16, knap7, s0le6, band_5.762_00/01/02 of E-0051 cfgs.json), matched by arch hash. Read-only. -> results/inventory.json"""
import json, glob, hashlib, collections
CF = {c['name']: c['arch'] for c in json.load(open('experiments/E-0051/results/inputs/cfgs.json'))['qwen3']}
h8 = lambda a: hashlib.sha256(json.dumps(a, sort_keys=True, separators=(',', ':')).encode()).hexdigest()[:8]
E22 = '/NAS/SJ/actquant/rloop/experiments/E-0022/results/p1'
E53 = '/SSD/actquant_rloop/E-0053/a100'
inv = {'cfg_hash': {n: h8(CF[n]) for n in ['knap7', 's0le6', 'band_5.762_00', 'band_5.762_01', 'band_5.762_02']}, 'sources': {}}
for f in sorted(glob.glob(E22 + '/*.jsonl')):
    rows = [json.loads(l) for l in open(f)]
    inv['sources'][f] = dict(cfg=rows[0]['cfg'], stack='E-0022 A100-SXM4-80GB', tasks=dict(collections.Counter(r['task'] for r in rows)))
for f in sorted(glob.glob(E53 + '/*/*.jsonl')):
    rows = [json.loads(l) for l in open(f)]
    inv['sources'][f] = dict(arm=f.split('/')[-2], arch_sha8=rows[0]['arch_sha8'], stack='HELMET-200 A100 (copied by E-0053)', n=len(rows))
cov = collections.defaultdict(set)
for f, s in inv['sources'].items():
    for n, hh in inv['cfg_hash'].items():
        if s.get('cfg') == n or s.get('arch_sha8') == hh:
            for t in (s.get('tasks') or {f.split('/')[-1][:-6]: s['n']}):
                cov[t].add(n)
inv['coverage_task_to_cfgs'] = {t: sorted(v) for t, v in sorted(cov.items())}
inv['fp16_stored'] = {f: s['n'] for f, s in inv['sources'].items() if s.get('arm') == 'fp16_50'}
json.dump(inv, open('experiments/E-0060/results/inventory.json', 'w'), indent=1)
print(json.dumps(inv['cfg_hash'])); print(json.dumps(inv['coverage_task_to_cfgs'], indent=0)); print(json.dumps(inv['fp16_stored']))
