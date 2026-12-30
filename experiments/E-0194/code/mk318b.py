"""mk318b.py (host; p160): the UNCUT row under the fill rule for the split of mk318s.py: rows E, R and B (8 bit + 8 slots, KV 4 to the end, write rule fill; R's place for the dummy K cut) of the 20 texts of fM1..4 -> q179c50V_fB1, 2; ../info318b.json. READ: (V - B) / (G - B), (K - B) / (G - B) and the interaction, over G's span; forecast before any output, from V + K = 1.153, 1.287 of G if state and KV cuts add: B / G .15 at 4K, .29 at 8K"""
import json,mk317e as E
J={};O={1:[],2:[]};I=json.load(open('../info318s.json'))
for b in(1,2,3,4):
    D=E.load(f'q179c50V_fM{b}');R={x['group']:x for x in D['rows'] if x['meta']['arm']=='s300gR'}
    for x in D['rows']:
        a=x['meta']['arm'];o=O[(b+1)//2]
        if a in('s300gE','s300gR'): o.append(x)
        elif a=='s300gGN4_50':
            r=x['rid'].replace('_300gGN4_50','_300gB');assert r!=x['rid'];o.append(dict(x,rid=r,meta=dict(x['meta'],tab=R[x['group']]['meta']['tab'],M=10**9,arm='s300gB',by='step 318 b: uncut under fill')))
for k,o in O.items(): print(k,len(o),{y['meta']['arm'] for y in o});E.dump(E.path(f'q179c50V_fB{k}'),dict(D,mf=len(o),rows=o),False)
