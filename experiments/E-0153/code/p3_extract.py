"""p3 step 1: per-cell (item, seed) accuracy for plans in 6.5-7.5 MB and the 9 MB secondary set (D82, DG82, DW82=DW16). Reads E-0132 acc*/ pm + pu files."""
import json, glob, os, sys, hashlib, numpy as np, torch
R='/SSD/actquant_rloop/E-0132'; D=128
def hb(b): return 4*D*D if b==32 else 2*D*D if b==16 else b*D*D//8+2*D+(2*D*D//32 if b==2 else 2*D)
QPH=8*(D+D+8); n=768
sc=json.load(open('results/p1_scores.json'))['plans']
byname={v['name']:k for k,v in sc.items()}
out={}; cache={}
for d in ['acc12','acc26','acc52','acc138']:
  for f in sorted(glob.glob(f'{R}/{d}/*_pm.jsonl')):
    arm=os.path.basename(f)[:-9]; pu=f'{R}/{d}/pu_{arm}.jsonl'
    if not os.path.exists(pu): continue
    pm=[json.loads(l) for l in open(f)]
    if not pm: continue
    r0=pm[0]; s32=r0.get('s32'); kv=r0['kv']; kvp=r0.get('kvplan')
    if s32 in (None,'None') or r0['cap']!=16384: continue
    key=(kv,kvp,s32)
    if key not in cache:
      try:
        p=torch.load(s32,weights_only=False); bits=np.concatenate([p['plan'][l][0].numpy() for l in range(24)]).astype(int)
      except Exception: cache[key]=None; continue
      W=None
      if kv in('K2','K3','K4'): W=[int(kv[1])]*16
      elif kv=='MIX' and kvp and os.path.exists(kvp):
        Wj=json.load(open(kvp))['W']; W=[Wj[l][0][k] for l in range(8) for k in (0,1)]
      cache[key]=(bits,W,int(sum(hb(int(b)) for b in bits)+QPH*n+96))
    if cache[key] is None: continue
    bits,W,B=cache[key]
    if W is None or not (6.5e6<=B<=7.5e6 or 8.9e6<=B<=9.2e6): continue
    vals={}
    for l in open(pu):
      r=json.loads(l)
      if 'value' in r and r.get('id') is not None: vals[(r['id'],r['k'])]=float(r['value'])
    pid=hashlib.md5((json.dumps(W)+json.dumps(bits.tolist())).encode()).hexdigest()[:6]
    o=out.setdefault(pid,dict(pid=pid,bytes=B,W=W,bits_hist={int(b):int((bits==b).sum()) for b in set(bits)},bits=bits.tolist(),arms=[]))
    cells={}
    for x in pm:
      v=vals.get((x['id'],x['k']))
      if v is None: continue
      cells[f"{x['id']}|{x.get('seed')}"]=v
    o['arms'].append(dict(file=f'{d}/{arm}',cells=cells,n=len(cells)))
json.dump(out,open(sys.argv[1],'w'))
print(len(out),'plans')
