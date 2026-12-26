"""wrong134.py (host): post hoc, step 134: finished but wrong puzzle answers of each plan: what is wrong with them (JSON not readable / no solution part / cells wrong), and the length at which they ended"""
import json
O='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/'
J=lambda f:map(json.loads,open(f))
import os
for n,a in dict(E32='EA',W32='GW',D32='GD',D32e='EB',DB7='EC',HX='KC',E32_746='FA',DB7_746='FC',HX_746='FH').items():
    c={};ex=[]
    for t in('math','zebra'):
        U={}
        for e in('','_e35'):
            f=O+f'pu_d13{a}_{t}{e}.jsonl'
            if os.path.exists(f): U.update({u['id']:u for u in J(f)})
        R={r['id']:r for r in J(O+f'rows_d13{a}_{t}.jsonl')}
        for k,u in U.items():
            if u['value']>0 or u['hit_cap'] or u['n_gen']>8192: continue
            s=R[k]['text'].split('</think>')[-1].replace('<|im_end|>','').strip();b=s[s.index('{'):] if '{' in s else ''
            try: d=json.loads(b[:b.rindex('}')+1]);w='no solution part' if 'solution' not in d else 'cells wrong'
            except Exception: w='broken JSON'
            if t=='math': w='maths wrong'
            c[w]=c.get(w,0)+1;ex.append((w,k,u['n_gen'],s[-160:].replace('\n',' ')))
    print('##',n,c)
    if n in('W32','D32','E32'):
        for x in ex: print('  ',x)
