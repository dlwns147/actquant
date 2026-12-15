"""E-0126 p8: accuracy of run126 jsonl rows (text based: last \\boxed after </think>, mathscore.is_equiv). usage: accsum126.py f1.jsonl [f2.jsonl ...]"""
import sys, json
sys.path.insert(0, '/SSD/actquant_rloop/work/rloop/experiments/E-0074/code')
import mathscore as M
for fn in sys.argv[1:]:
    rows = [json.loads(l) for l in open(fn)]; ok = n = cap = 0
    for r in rows:
        t = r['text']; n += 1; cap += bool(r['hit_cap'])
        if r['hit_cap'] or '</think>' not in t: continue
        a = M.last_boxed(t.split('</think>')[-1].replace('<|im_end|>', ''))
        ok += bool(a is not None and M.is_equiv(a, r['gold']))
    print(f'{fn.split("/")[-1]}: n {n} correct {ok} ({100 * ok / max(n, 1):.1f} %) hit_cap {cap} mean tok {sum(r["n_tokens"] for r in rows) / max(n, 1):.0f}')
