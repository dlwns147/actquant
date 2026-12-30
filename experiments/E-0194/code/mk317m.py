"""mk317m.py [--dry] (host; prepared 12-31 for round i18, nothing run before its decision): main tasks at .50, sources for mk317e.py f under names it takes: q179ka1G, ka2G = q179a50PX0, 1 (N4, G, 200 items x 2 seeds), kb1G, kb2G = q179b50PX0, 1 (N8, G on file from step 305 a). Same rows, prompts, seeds, caps, tables. ka?G ARE run (G is not on file at N4), kb?G are sources only"""
import json,re,sys
P='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/'
for s,o in(('q179a50PX0','ka1G'),('q179a50PX1','ka2G'),('q179b50PX0','kb1G'),('q179b50PX1','kb2G')):
    d=json.load(open(P+s+'.json'));a=d['rows'][0]['meta']['arm'];r=d['rows'][0]['rid'];tag=a[1:];t=json.dumps(d);n=t.count(tag);assert all(x['rid'].count(tag)==1 and x['meta']['arm'][1:]==tag for x in d['rows']);t=t.replace(tag,'79'+o);d=json.loads(t);print(s,len(d['rows']),'rows',a,r,'->',d['rows'][0]['rid'],'changed',n,d['rows'][0]['meta']['by'],d.get('driver'))
    if '--dry' not in sys.argv: json.dump(d,open(P+f'q179{o}.json','x'))
