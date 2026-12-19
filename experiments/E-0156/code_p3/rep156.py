import json,glob,zlib,statistics as st,sys
# onset of degeneration: first 1K-char window (after it, all later windows) with zlib ratio < 0.2 on 4K-char windows
def onset(t,w=4000):
    R=[len(zlib.compress(t[i:i+w].encode()))/max(1,len(t[i:i+w].encode())) for i in range(0,max(1,len(t)-w+1),w)]
    k=len(R)
    while k>0 and R[k-1]<0.2:k-=1
    return (k*w/len(t) if k<len(R) else None), R[-1]
for d,arms in(("acc156",["DP579","STEP579","fp32"]),("acc156p2",["P52DB77","EQ8M47","ASTEP7","APACE7"]),("acc156p3",["PACE48","GGA644","DP644"])):
  for a in arms:
    for t in("math","zebra"):
      n=c=l=0;on=[]
      for f in glob.glob(f"{d}/{t}_{a}_k*_pm.jsonl"):
        for L in open(f):
          r=json.loads(L);n+=1
          if r["hit_cap"]:
            c+=1;o,_=onset(r["text"])
            if o is not None:l+=1;on.append(o*r["n_gen"])
      print(f"{a:8s} {t:5s} n {n} cap {c} capped-and-looping {l} median onset tok {st.median(on) if on else float('nan'):.0f}",flush=True)
print()
for t in("zebra","math"):
  rs=[json.loads(L) for L in open(glob.glob(f"acc156p2/{t}_ASTEP7_k01_pm.jsonl")[0])]
  rs=sorted([r for r in rs if r["hit_cap"]],key=lambda r:r["id"])
  for r in rs[::len(rs)//3][:3]:
    x=r["text"];print("##",r["id"],"k",r["k"])
    for p in(0.02,0.1,0.25,0.5,0.98): print(f"  [{p}]",repr(x[int(p*len(x)):][:230]))
