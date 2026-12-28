"""fmt226.py (host): ended puzzle answers graded wrong: is the GRID right and only a key / the spelling broken? values compared house by house, keys ignored"""
import json,re,os,collections
A='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';B=A+'E-0194/b/results/'
from tokenizers import Tokenizer
T=Tokenizer.from_file(A+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');G={}
for f in ['side_215.json','side_220.json','side_222.json','side_219.json']+[x for x in os.listdir(B) if x.startswith('side_cal_')]: G.update(json.load(open(B+f)))
for a in('hR','hV','hC','hF','hD','hW','fR','fS','fW','fY'):
    c=collections.Counter();miss=0
    for s in '12':
        p=A+f'E-0194/b/q179c50V_{a}{s}.jsonl'
        if not os.path.exists(p): miss+=1;continue
        for l in open(p):
            if '"task": "math"' in l: continue
            x=json.loads(l)
            if not x['stopped']: c['cut']+=1;continue
            y=G[f"{a}{s}|{x['group'].split('_')[0]}"]
            if y['right']: c['right']+=1;continue
            g=x['gen'];q=T.decode(g[g.index(248069):]) if 248069 in g else '';i=q.lower().rfind('solution"');b=q[i:].lower() if i>=0 else '';gd=x['meta']['gold'];gd=eval(gd) if isinstance(gd,str) else gd;h={}
            for k,z in re.findall(r'"\s*house\s*(\d)\s*"\s*:\s*\{([^}]*)\}',b): h[int(k)]=sorted(v.strip() for v in re.findall(r':\s*"([^"]*)"',z))
            c['grid right, keys broken' if all(h.get(int(r[0]))==sorted(v.lower() for v in r[1:]) for r in gd['rows']) else 'no answer after thinking' if not b else 'grid wrong']+=1
    print(a,dict(c),'files missing',miss)
