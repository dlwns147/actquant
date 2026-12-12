"""E-0098 exec_17: MATH accuracy of the vLLM fake-quant rows vs the packed engine98j rows (E-0100 raw98j), paired by item, cap 16,384.
Both scored by finalize87.score(row, 16384, tok) (rows of the packed engine ran to 32,768: tokens past 16,384 do not count, as a cap-16,384 run).
usage (tf5 env, cd $TF5): python score98v.py <vllm prod dir> <raw98j dir> [arms] -> markdown table on stdout, JSON in <prod dir>/score98v.json"""
import collections, json, os, sys
sys.path[:0] = ['/SSD/actquant_rloop/work/rloop/experiments/E-0087/code', '/SSD/actquant_rloop/work/rloop/experiments/E-0074/code', '/SSD/actquant_rloop/work/rloop/experiments/E-0068/code']
import finalize87 as F
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B')
P, J = sys.argv[1], sys.argv[2]; arms = sys.argv[3].split(',') if len(sys.argv) > 3 else ['A0', 'R', 'K', 'K2', 'S5', 'K3S5', 'K2S5']
CAP = 16384


def load(fn):
    d = {}
    if not os.path.exists(fn): return d
    for l in open(fn):
        r = json.loads(l); s = F.score(r, CAP, tok); d[r['id']] = dict(c=float(s['correct']), cap=float(len(r['gen_ids']) >= CAP and not s.get('stopped', False)), n=min(len(r['gen_ids']), CAP), pre=r.get('preempted', 0))
    return d


out = {}; L = ['| arm | set | n vLLM | acc vLLM | n packed98j | acc packed | paired n | diff vLLM - packed [95% boot] | cap-hit vLLM / packed | mean tokens vLLM / packed | preempted rows |', '|---|---|---|---|---|---|---|---|---|---|---|']
for a in arms:
    for s in ('short200', 'e90'):
        v = load(f'{P}/{a}_{s}.jsonl'); p = load(f'{J}/{a}_{s}.jsonl') if a != 'A0' else {}
        if not v: continue
        pr = F.paired({k: x['c'] for k, x in v.items()}, {k: x['c'] for k, x in p.items()}) if p else None
        m = lambda d, f: sum(f(x) for x in d.values()) / max(len(d), 1)
        rec = dict(arm=a, set=s, n_v=len(v), acc_v=m(v, lambda x: x['c']), n_p=len(p), acc_p=m(p, lambda x: x['c']) if p else None, paired=pr,
                   cap_v=m(v, lambda x: x['cap']), cap_p=m(p, lambda x: x['cap']) if p else None, tok_v=m(v, lambda x: x['n']), tok_p=m(p, lambda x: x['n']) if p else None,
                   preempted=sum(1 for x in v.values() if x['pre']))
        out[f'{a}_{s}'] = rec
        ps = f"{pr['n']} | {pr['diff']:+.3f} [{pr['lo']:+.3f}, {pr['hi']:+.3f}]" if pr else '- | -'
        L.append(f"| {a} | {s} | {len(v)} | {rec['acc_v']:.3f} | {len(p)} | {rec['acc_p']:.3f} | {ps} | {rec['cap_v']:.3f} / {rec['cap_p']:.3f} | {rec['tok_v']:.0f} / {rec['tok_p']:.0f} | {rec['preempted']} |" if p else
                 f"| {a} | {s} | {len(v)} | {rec['acc_v']:.3f} | - | - | - | - | {rec['cap_v']:.3f} / - | {rec['tok_v']:.0f} / - | {rec['preempted']} |")
json.dump(out, open(f'{P}/score98v.json', 'w'), indent=1)
print('\n'.join(L))
