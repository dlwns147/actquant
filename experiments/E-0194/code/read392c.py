"""read392c.py (host): step 322's 20-counter gates read again with read392b.form"""
import json,numpy as np,tokenizers,mk318c as S,grade269 as G,read392b as R
for key,hf in(('h1r7','tiiuae/Falcon-H1R-7B'),('nemo4b','nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16')):
    T=tokenizers.Tokenizer.from_file(f'/data-store1/leesangjun/SSD/huggingface/{hf}/tokenizer.json');X=[r for r in json.load(open(R.D+f'E-0191/specs/gate322_{key}.json'))['rows'] if r['task']=='cnt'];ids={r['rid']:r['item'] for r in X};O=[q for q in map(json.loads,open(R.D+f'E-0194/b/gate322_{key}.jsonl')) if q['rid'] in ids]
    for f,t in((str,'old form'),(R.form,'WIDENED')): R.show(f'{key} 20 counters {t} ({len(O)} texts)',np.stack([G.one(*S.gen(ids[q['rid']]),f(T.decode(q['gen']))) for q in O]),np.mean([q['stopped'] for q in O]))
