"""smoke163.py REF.jsonl NEW.jsonl: outputs of the packed store against the BF16 store, same spec, same batch
Must be equal: ledger, widths, bytes, conversions at every token both rows reached (they follow from the token count, not from the text). Tokens: equal up to the first draw that a last BF16 digit turns; from there on the texts are two draws of one model.
PASS: the above + over the steps before a row's split the recorded log-probability of the written token differs by at most .02 in the median and .5 at the 99th percentile (a logit is BF16: one step at 16 to 32 is .125)"""
import sys,json,numpy as np
A,B=sys.argv[1:3];rd=lambda f:{r['rid']:r for r in map(json.loads,open(f))};a,b=rd(A),rd(B);p,q=(dict(np.load(f+'.j107.npz')) for f in(A,B));bad=0;D=[]
assert list(p['rids'])==list(q['rids'])
for r,i in enumerate(p['rids']):
    g,h=a[i]['gen'],b[i]['gen'];m=min(len(g),len(h));k=next((z for z in range(m) if g[z]!=h[z]),m);u,v=(np.array(x['st'][:max(k-1,0)],float).reshape(-1,5) for x in(a[i],b[i]));assert len(u)==len(v);d=np.abs(u[:,0]-v[:,0]);D.append(d);n=int(min(p['last'][r],q['last'][r]))+1;sa,sb=int(p['state'][r]),int(q['state'][r])
    e=[c for c in('ledger','pw','n2') if not np.array_equal(p[c][r,:n],q[c][r,:n])]+(['state'] if sa!=sb and min(x for x in(sa,sb) if x>0)<n else []);bad+=bool(e) or k<1;t=np.flatnonzero(p['pw'][r,:n,1]+p['pw'][r,:n,2]);print(f'{i}: the same {k} of {len(g)} / {len(h)} tokens; first 3-bit block at {t[0] if len(t) else -1}, first 2-bit block at {int(p["first"][r])} cached tokens (prompt {p["plen"][r]}); |log p| apart before the split: median {np.median(d) if len(d) else 0:.4f}, largest {d.max() if len(d) else 0:.3f}; ledger and widths '+('DIFFER '+str(e) if e else 'the same'))
d=np.concatenate(D);m,n=(np.median(d),np.percentile(d,99)) if len(d) else (9,9);bad+=not(m<=.02 and n<=.5);print(f'{len(d)} steps before a split: |log p| apart median {m:.4f}, 99 % {n:.3f}')
for f in(A,B):
    try: x=json.load(open(f+'.p163.json'));y=json.load(open(f+'.info.json'));print(f'{x["store"]:7s} peak {x["peak"]/2**30:.2f} GiB (before the slice {x["before_slice"]/2**30:.2f}), {y["steps"]/y["wall"]:.1f} steps/s with start-up, wall {y["wall"]:.0f} s')
    except OSError: pass
print('smoke163','FAIL' if bad else 'PASS');sys.exit(bool(bad))
