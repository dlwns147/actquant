"""mk194p6.py: step 35 for step 36's arms: e35_HET / e35_HPT cut into chunks by replay length (e35_ARM_c0..), and the development texts of ARM (fARM_*.jsonl or the older files) that ended inside the thinking -> e35f_ARM.json. Args: b:ARM | f:ARM"""
import sys,json,glob
R='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';S=R+'E-0191/specs/'
def cut(n,J,m=70):
    r=sorted(J['rows'],key=lambda r:r['t_b']);c=[r[i:i+m] for i in range(0,len(r),m)]
    for i,q in enumerate(c): json.dump(dict(J,rows=q),open(S+f'{n}_c{i}.json','w'))
    print(n,len(r),'texts in',len(c),'chunks')
for z in sys.argv[1:]:
    w,a=z.split(':')
    if w=='b': cut(f'e35_{a}',json.load(open(S+f'e35_{a}.json')));continue
    o=[];tot=0
    for k in('0a','0b','1a','1b'):
        sp={r['rid']:r for r in json.load(open(S+f'f{a}_{k}.json'))['rows']}
        for l in open(R+f'E-0191/out/f/f{a}_{k}.jsonl'):
            i,e=l.index('"st": ['),l.rindex('"stopped"');r=json.loads(l[:i]+l[e:]);g=r['gen'];tot+=1
            if not r['stopped'] or 248069 in g: continue
            x=sp[r['rid']];h=list(g);assert h[-1] in(248046,248044);h[-1]=248069;x['meta']['seedset']=k[0];x.update(rid=x['rid']+'e'+k[0],hist=h,t_b=len(h),after='free');o.append(x)
    print(a,'of',tot);cut(f'e35f_{a}',{'plan':'HX1017','rows':o})
