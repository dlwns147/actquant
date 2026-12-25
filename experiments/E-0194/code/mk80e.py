"""mk80e.py ARM...: end rule (step 35) for the arms of step 80: every text that ended inside the thinking: same prompt, seed, map, tokens replayed, the end token replaced by </think>, then free -> E-0191/specs/e35_ARM.json. Host"""
import sys,json
B='/data-store1/leesangjun/SSD/SJ/actquant_rloop/'
def slim(f):
    for l in open(f): i,e=l.index('"st": ['),l.rindex('"stopped"');yield json.loads(l[:i]+l[e:])
for a in sys.argv[1:]:
    o=[];n=0
    for k in range(8):
        S=json.load(open(B+f'E-0191/specs/b{a}_{k:02d}.json'));open(B+f'E-0194/b/{a}_{k:02d}.jsonl.info.json');G={r['group']:r for r in slim(B+f'E-0194/b/{a}_{k:02d}.jsonl')};assert len(G)==len(S['rows'])
        for x in S['rows']:
            g=G[x['group']];n+=1;h=list(g['gen'])
            if not g['stopped'] or 248069 in h: continue
            assert h[-1] in(248046,248044),h[-3:];h[-1]=248069;x.update(rid=x['group']+'_'+a+'e',hist=h,t_b=len(h),after='free');o.append(x)
    assert n==634;print(a,len(o),'of',n,'ended inside the thinking, longest replay',max([r['t_b'] for r in o],default=0))
    if o: json.dump(dict(plan='HX1017' if a[:3]=='HCF' else 'A2',rows=o),open(B+f'E-0191/specs/e35_{a}.json','w'))
