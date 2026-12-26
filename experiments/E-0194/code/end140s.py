"""end140s.py ARM: mk140.end for seed 1 only (parts 00 to 03) -> e35_d40ARM1"""
import json,sys,glob,os
import mk140 as M
def end(a):
    o=[];N=0;TE=M.K.K7.TE
    for f in sorted(glob.glob(M.R+f'bd40{a}_0[0-3].json')):
        n=os.path.basename(f)[:-5];d=json.load(open(f));h_=M.E+n[1:]+'.jsonl';open(h_+'.info.json');S={x['rid']:x for x in d['rows']};Z={r['rid']:r for r in M.K.K7.slim(h_)};assert set(Z)==set(S)
        for g,x in S.items():
            h=list(Z[g]['gen']);N+=1;assert Z[g]['stopped'] or len(h)==x['n_end']
            if not Z[g]['stopped'] or TE in h: continue
            assert h[-1] in(248046,248044);h[-1]=TE;x.update(rid=x['rid']+'e',hist=h,t_b=len(h));o.append(x)
    print(a,len(o),'of',N,'ended inside the thinking')
    if o: json.dump(dict(M.head(a[1]),rows=o),open(M.R+f'e35_d40{a}1.json','w'))
for a in sys.argv[1:]: end(a)
