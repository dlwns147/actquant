"""freshmath194.py (v2): never-used MATH TRAIN problems for step 62b. v1 (freshmath194_v1.py: id in no file at all) left 0: all 7,257 were once length-screened with the uncompressed-state model. Used = the project's audited definition (E-0187 items187.py: every scoring / selection / calibration / panel file, screens and listings apart) with its id scan extended to E-0189..E-0194. Left: classes by the accuracy-blind length screen (one exact-state run, no gold read): 2-16K tokens, capped, shorter"""
import json,re,os,collections,hashlib
s=open('/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0187/code/items187.py').read();i=s.index('# stratified draw to the 730 bin mix');s=s[:i].replace('range(170, 189)','range(170, 195)');assert 'range(170, 195)' in s
g={'__name__':'x','__file__':'x'};exec(compile(s[s.index('import json'):],'items187','exec'),g)
P,a0,um,ut,th=g['P'],g['a0'],g['used_m'],g['used_txt'],g['th'];F=[i for i in P if i not in um and th(P[i]['user']) not in ut]
c=lambda i:'unscreened' if i not in a0 else 'capped' if a0[i][2] or a0[i][1]>=16384 else '2-16K' if a0[i][1]>=2048 else 'short'
C=collections.defaultdict(list)
for i in sorted(F,key=lambda i:int(P[i]['idx'])): C[c(i)].append(i)
print('pool',len(P),'used in pool',len(set(P)&um),'left',len(F),{k:(len(v),dict(collections.Counter(P[i]['level'] for i in v))) for k,v in C.items()})
json.dump({k:[dict(id=i,idx=str(P[i]['idx']),user=P[i]['user'],gold=P[i]['gold'],level=P[i]['level'],subject=P[i]['subject'],a0_len=a0[i][1] if i in a0 else None) for i in v] for k,v in C.items()},open('/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/MATH_LEFT194.json','w'));print('written')
