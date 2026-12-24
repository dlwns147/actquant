"""mk194p5.py ARM...: step 35 specs. Every benchmark text of ARM that ended with <|im_end|> / end token while its thinking was open: same prompt, seed and bits, tokens replayed, the end token replaced by </think> (248069), then free. -> E-0191/specs/e35_ARM.json. Arms without such a text get no file"""
import sys,json
R='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';A=json.load;SP={'DBR':('s3DBR_%02d',range(8)),'RSR':('bHF_%02d',range(8)),'D22':('bD22_%02d',range(8)),'HC':('bHC_%02d',range(8)),'C9u':('bC9u_%02d',range(8)),'D9u':('bD9u_%02d',range(8)),'DB7u':('bDB7u_%02d',range(8)),'DB7v':('bDB7v_%02d',range(8)),'F0':('bF0_%02d',range(8)),'F1':('bF1_%02d',range(8)),'DBX':('bDBX_%02d',range(8)),'HC2':('bHC2_%02d',range(8)),'RSR2':('bRSR2_%02d',range(8)),'DBX2':('bDBX2_%02d',range(8)),**{a:(f'b{a}_%02d',range(8)) for a in('F3','F3m','F3p','F3u','A2u')},'F1u':('bF1u_%02d',range(8)),'HPT':('bHPT_%02d',range(8)),'HET':('bHET_%02d',range(8)),'ET':('p32_ET_%s',('m','z0','z1')),'PT':('p32_PT_%s',('m','z0','z1'))}
for a in sys.argv[1:]:
    f,ks=SP[a];o=[];d='E-0190/results/s2' if a=='RSR' else 'E-0190/results/s3' if a=='DBR' else 'E-0194/b/results'
    G={w['id']:w for t in('math','zebra') for w in map(json.loads,open(R+d+f'/rows_{a}_{t}.jsonl'))}
    for k in ks:
        J=A(open((R+'E-0190/specs/' if a=='DBR' else R+'E-0191/specs/')+f%k+'.json'));pl=J['plan']
        for r in J['rows']:
            g=G[r['group']]
            if g['hit_cap'] or 248069 in g['gen_ids']: continue
            h=list(g['gen_ids']);assert h[-1] in(248046,248044),h[-3:];h[-1]=248069
            r['meta'].pop('res',None) if a=='RSR' else None
            if r['actions']: r['sched']=[[1,r['actions']]];r['actions']=[]
            r.update(rid=r['group']+'_'+a+'e',hist=h,t_b=len(h),after='free');o.append(r)
    print(a,pl,len(o),'texts, tokens replayed at most',max([r['t_b'] for r in o],default=0))
    if o: json.dump({'plan':pl,'rows':o},open(R+f'E-0191/specs/e35_{a}.json','w'))
