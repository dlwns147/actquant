"""E-0169 p2: from the 512 bf16-teacher traces build (1) the trace manifest + stats, (2) the frozen selector rule file, (3) the item files and the queue.
vllm-venv python (tokenizer). usage: mksel169.py [--stage manifest|items]   cwd = /SSD/actquant_rloop/E-0169/p2"""
import json, hashlib, glob, sys, os, statistics
from transformers import AutoTokenizer
P = '/SSD/actquant_rloop/E-0169/p2'; M = '/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B'; IM_END = 151645; CAP = 16384
sha = lambda b: hashlib.sha256(b if isinstance(b, bytes) else b.encode()).hexdigest()
tok = AutoTokenizer.from_pretrained(M); THINK_END = tok.convert_tokens_to_ids('</think>')
stage = sys.argv[sys.argv.index('--stage') + 1] if '--stage' in sys.argv else 'manifest'
prompts = {x['id']: x for x in json.load(open(f'{P}/prompts512.json'))}
rows = {}
for f in sorted(glob.glob(f'{P}/traces/teacher_s*.jsonl')):
    for l in open(f): r = json.loads(l); rows[r['id']] = r
assert len(rows) == 512, len(rows)
ids_of = lambda x: tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
tr = []
for x in sorted(prompts.values(), key=lambda x: x['idx']):
    r = rows[x['id']]; g = r['gen_ids']; te = [i for i, t in enumerate(g) if t == THINK_END]
    L = te[0] if te else len(g)                       # reasoning length = tokens before </think> (all tokens when none)
    m = (L // 2) // 128 * 128                         # midpoint rounded down to a multiple of 128
    tr.append(dict(id=x['id'], idx=x['idx'], src_row=x['src_row'], n_in=r['n_in'], n_gen=len(g), ended=r['ended'], think_end=bool(te), reasoning_len=L, prefix_len=m, gen_sha256=sha(json.dumps(g))))
if stage == 'manifest':
    man = json.dumps(dict(source='agentica-org DeepScaleR-Preview (non-benchmark pool, seed 169, E-0169/p2/pool_audit.json); bf16 teacher = original Qwen3.5-4B weights, plain vLLM, T 1.0 top_p 0.95 top_k 20, cap 16384, seed 169000+idx',
                          prompts_sha256=sha(open(f'{P}/prompts512.json').read()), traces=tr), sort_keys=True, indent=0)
    open(f'{P}/manifest169.json', 'w').write(man); open(f'{P}/manifest169.json.sha256', 'w').write(sha(man) + '\n')
    n = [t['n_gen'] for t in tr]; q = statistics.quantiles(n, n=10)
    print('manifest sha256', sha(man)); print('traces', len(tr), 'ended by themselves (IM_END)', sum(t['ended'] for t in tr), 'with </think>', sum(t['think_end'] for t in tr), 'capped', sum(not t['ended'] for t in tr))
    print('n_gen mean', statistics.mean(n), 'median', statistics.median(n), 'deciles', [int(v) for v in q], 'min', min(n), 'max', max(n))
    pl = [t['prefix_len'] for t in tr]; print('prefix_len mean', statistics.mean(pl), 'zero', sum(p == 0 for p in pl), 'median', statistics.median(pl))
    sys.exit(0)
# items: control = original prompt, cap 16384; A1 = prompt + teacher reasoning prefix, cap 16384 - prefix
assert os.path.exists(f'{P}/manifest169.json.sha256')
ctl, a1 = [], []
for t in tr:
    x = prompts[t['id']]; ids = ids_of(x); assert len(ids) == t['n_in']
    ctl.append(dict(id=t['id'], idx=t['idx'], prompt_ids=ids, cap=CAP, prefix_len=0))
    m = t['prefix_len']; g = rows[t['id']]['gen_ids']
    a1.append(dict(id=t['id'], idx=t['idx'], prompt_ids=ids + g[:m], cap=CAP - m, prefix_len=m))
os.makedirs(f'{P}/items', exist_ok=True)
json.dump(ctl, open(f'{P}/items/sel_control.json', 'w')); json.dump(a1, open(f'{P}/items/sel_a1.json', 'w'))
print('items', len(ctl), len(a1), 'a1 prompt lens max', max(len(x['prompt_ids']) for x in a1), 'sha', sha(open(f'{P}/items/sel_a1.json').read())[:16], sha(open(f'{P}/items/sel_control.json').read())[:16])
