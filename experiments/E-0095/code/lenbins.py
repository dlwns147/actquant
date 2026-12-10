import json,collections
bins=[(0,1000),(1000,4000),(4000,8000),(8000,16000),(16000,10**9)]
c=collections.defaultdict(lambda:collections.Counter())
for l in open("results/outputs.jsonl"):
    d=json.loads(l)
    if d["endpoint"]!="think": continue
    b=next(f"{lo}-{hi}" for lo,hi in bins if lo<=d["n_tokens"]<hi) if d["n_tokens"]<16384 else "cap(16384)"
    t="correct" if d["ftype"]=="correct" else ("cap/unfinished" if d["hit_cap"] else "wrong")
    c[(d["model"],d["arm"],b)][t]+=1
out=["| model | arm | tokens bin | correct | wrong answer | cap/unfinished |","|---|---|---|---|---|---|"]
for k in sorted(c): out.append(f"| {k[0]} | {k[1]} | {k[2]} | {c[k]['correct']} | {c[k]['wrong']} | {c[k]['cap/unfinished']} |")
open("results/lenbins.md","w").write("\n".join(out)+"\n"); print("\n".join(out))
