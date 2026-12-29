"""chk122.py (host): partner p122's test. Puzzles of step 248 (rise after) against 250 (rise before), same thinking and seed: BENCHMARK grade (not my parser), right <-> wrong by the number of answer tokens that stood at 2 bit in 248; with 97 to 128 such tokens the earlier rise changes at most 31 thinking tokens"""
import json,collections
R='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/side_246_';SP='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0191/specs/q179c50V_z'
O=collections.defaultdict(collections.Counter)
for q in('b60','b50'):
    z,x=({k.split('|')[1]:v for k,v in json.load(open(R+c+q+'.json')).items()} for c in 'zx');assert set(z)==set(x)
    for s in '01':
        for r in json.load(open(SP+q+s+'.json'))['rows']:
            if r['meta']['task']!='zebra': continue
            i=r['rid'].split('_')[0]+'#'+r['rid'][-1];p=len(r['prompt_ids'])+len(r['hist']);g=-(-(p+1)//128)*128-p;b=min((g-1)//32,3);a=(z[i]['right']>0,x[i]['right']>0)
            for k in((q,b),('both',b),(q,'all')): O[k][a]+=1;O[k]['n']+=1;O[k]['open_z']+=not z[i]['stopped'];O[k]['open_x']+=not x[i]['stopped']
for k in sorted(O,key=str): c=O[k];n=c['n'];print(k[0],{0:'1-32',1:'33-64',2:'65-96',3:'97-128'}.get(k[1],'all'),'answers at 2 bit | n',n,'| right after %.1f before %.1f'%(100*(c[1,1]+c[1,0])/n,100*(c[1,1]+c[0,1])/n),'| won',c[0,1],'lost',c[1,0],'| not ended after, before',c['open_z'],c['open_x'])
