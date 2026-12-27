"""smoke164p.py REF.jsonl NEW.jsonl: joint164.py on given texts, packed store (NEW) against BF16 store (REF), same spec
Must be equal: ledger, unit counts, bytes, tokens at which every unit and every state head went down. The texts are given, so the log-probability of every token compares step by step: PASS if it differs by at most .02 in the median and .5 at the 99th percentile over all rows (limits of smoke163.py). Row R (nothing goes down) shows what summation order alone does"""
import sys,json,numpy as np
A,B=sys.argv[1:3];g=lambda f,k:dict(np.load(f'{f}.{k}.npz',allow_pickle=True));bad=[];p,q=g(A,'j107'),g(B,'j107');assert list(p['rids'])==list(q['rids'])
for k in('ledger','pw','n2','state','first','last','maxb'): np.array_equal(p[k],q[k]) or bad.append(k)
np.array_equal(g(A,'u164')['at'],g(B,'u164')['at']) or bad.append('units');a,b=g(A,'s158'),g(B,'s158')
for k in('ct','bits'): np.array_equal(a[k],b[k]) or bad.append('state heads '+k)      # ct: token at which a head went down
u,v=g(A,'r157'),g(B,'r157');D=[];K=[]
for r,i in enumerate(p['rids']):
    n=int(u['plen'][r]);e=n+int(u['n_end'][r])-1;c=slice(n,e);d=np.abs(u['lp'][r,c]-v['lp'][r,c]);D.append(d);t=u['top1'][r,c]!=v['top1'][r,c];x,y=(float(np.nansum(z['kl'][r,c])) for z in(u,v));print(f'{i}: {e-n} tokens, |log p| apart median {np.median(d):.4f}, 99 % {np.percentile(d,99):.3f}, largest {d.max():.3f}; first choice differs at {int(t.sum())}; KL to row R, sum: BF16 {x:.2f}, packed {y:.2f} nats')
d=np.concatenate(D);m,h=np.median(d),np.percentile(d,99);print(f'{len(d)} steps: median {m:.4f}, 99 % {h:.3f}; ledger, widths, tokens of every unit and head','DIFFER '+str(bad) if bad else 'the same')
for f in(A,B):
    try: x=json.load(open(f+'.p163.json'));y=json.load(open(f+'.info.json'));print(f'{x["store"]:7s} peak {x["peak"]/2**30:.2f} GiB (before the slice {x["before_slice"]/2**30:.2f}), {y["steps"]/y["wall"]:.1f} steps/s with start-up (the packed run has all checks on)')
    except OSError: pass
ok=not bad and m<=.02 and h<=.5;print('smoke164p','PASS' if ok else 'FAIL');sys.exit(not ok)
