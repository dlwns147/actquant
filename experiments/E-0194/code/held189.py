"""held189.py CELL ARMS (host, reads results/rows_*, pu_*): in texts cut by full memory, was the right answer already written in the thinking, and how many tokens before the cut?
zebra: every house of the gold grid with all its values within 450 characters after 'House i' (or a table row '| i |'), all houses inside one 3,500-character span; math: 'answer ... gold' within 60 characters, or \\boxed{gold}
sensitivity = the same rule on the thinking of texts that ended right; a mention is not a decision to stop, so the share is a reading of the text, not an accuracy"""
import json,re,sys
B='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/'
def zebra(t,g):
    g=json.loads(g) if isinstance(g,str) else g;h=g['header'];R=g['rows'];P=[]
    for r in R:
        i,v=str(r[0]),[re.escape(str(x).lower()) for x in r[1:]];p=[]
        for m in re.finditer(r'(?:house\s*\**\s*%s\b|\|\s*\**%s\**\s*\|)'%(i,i),t):
            w=t[m.end():m.end()+450];n=re.search(r'house\s*\**\s*\d|\n\s*\|\s*\**\d+\**\s*\|',w);w=w[:n.start()] if n else w
            if all(re.search(x,w) for x in v): p.append(m.start())
        if not p: return None
        P.append(p)
    for s in P[0]:
        e=[min((q for q in p if abs(q-s)<3500),default=None) for p in P]
        if None not in e: return max(e)
    return None
nz=lambda s:re.sub(r'\\left|\\right|\\!|\\,|\\ |\s|\$|\*|\\text\{([^}]*)\}|,(?=\d{3})',lambda m:m.group(1) or '',s).replace('dfrac','frac').lower()
def math(t,g):
    g=nz(str(g));u=[];
    for m in re.finditer(r'answer|boxed',t):
        w=nz(t[m.end():m.end()+90])[:60+len(g)]
        if re.search(r'(?<![\w.\-/])'+re.escape(g)+r'(?![\w/]|\.\d)',w): return m.start()
    return None
cell=sys.argv[1]
for a in sys.argv[2].split(','):
    for task in('zebra','math'):
        n=f'q179{cell}{a}_{task}.jsonl'
        try: rows=[json.loads(l) for l in open(B+'rows_'+n)];pu={}
        except Exception as e: print(a,task,'none');continue
        for l in open(B+('pu_'+n)): q=json.loads(l);pu[q['id'],q['seed']]=q
        c=[];ok=[];late=[]
        for r in rows:
            v=pu[r['id'],r['seed']];x=r['text'];th=x.split('</think>')[0];t=th.lower();p=(zebra if task=='zebra' else math)(t,r['gold']);f=None if p is None else (1-p/max(len(x),1))*r['n_gen']
            if '</think>' not in x: c.append(f)
            elif v['value']==1: ok.append((1-p/max(len(th),1))*r['n_gen'] if p is not None else None)
        g=[f for f in c if f is not None];s=[f for f in ok if f is not None];med=lambda z:sorted(z)[len(z)//2] if z else float('nan')
        print(f"{cell} {a} {task}: cut in the thinking {len(c)} of {len(rows)}; right answer already written {len(g)} ({100*len(g)/max(len(c),1):.0f} %), median {med(g):.0f} tokens before the cut | sensitivity on ended right {len(s)}/{len(ok)} ({100*len(s)/max(len(ok),1):.0f} %), median {med(s):.0f} tokens of thinking after it")
