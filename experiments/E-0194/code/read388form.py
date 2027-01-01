"""read388form.py (host): do the Qwen counter rows hold lines in other forms the grader misses? same rows graded old / widened (read392b.form)"""
import json,numpy as np,tokenizers,mk318c as S,grade269 as G,read392b as R
T=tokenizers.Tokenizer.from_file(G.D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json')
for a in('Og','H','Ob','Od'):
    O=[json.loads(l) for l in open(R.D+f'E-0194/b/q179kr1{a}.jsonl')][:100];I=[int(x['meta']['item'].split('_')[-1]) if isinstance(x['meta']['item'],str) and '_' in x['meta']['item'] else int(''.join(c for c in str(x['meta']['item']) if c.isdigit())) for x in json.load(open(R.D+f'E-0191/specs/q179kr1{a}.json'))['rows']]
    Y=[np.stack([G.one(*S.gen(i),f(T.decode(o['gen']))) for i,o in zip(I,O)]) for f in(str,R.form)];print(a,'right old %.2f widened %.2f | written old %.2f widened %.2f | lines that differ %d'%(*(100*(y[:,:,4]>0).mean() for y in Y),*(100*(y[:,:,3]==0).mean() for y in Y),(Y[0]!=Y[1]).any(-1).sum()))
