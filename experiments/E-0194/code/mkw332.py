"""mkw332.py (host): step 332: step 330 found no gain of our head choice in ANSWERS on Qwen counters. Is there a KL gain on those counters at all? 8 of its texts (the first 8 that the uncompressed model ends; given text = the uncompressed model's own), same tables as q179kd1G / q179kw1G, real gradual queue, KL to the exact state.
READ 12-31 11:0x before output (readw332.py): W / G summed to G's reach, bootstrap over texts. Interval above 1 = a KL gain exists there and does not reach the answers (KL on given text is no sufficient verdict); holding 1 = the KL gain of puzzles (1.11 to 1.32) is not there on counters and step 330 agrees with KL. Room for an effect either way is step 330's own: at most .5 points"""
import json,mkw322 as W,mk179 as K9
SP=K9.SP;B=json.load(open(f'{SP}/{W.NAME}.json'));T0={x['meta']['arm'][5:]:x for x in B['rows'][:4]};G,V=(json.load(open(f'{SP}/q179k{a}1G.json'))['rows'] for a in 'dw')
U={r['rid']:r for r in map(json.loads,open('/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/ucd318.jsonl'))};U={int(str(k).split('_')[1]) if '_' in str(k) else int(k):v for k,v in U.items()};O={int(r['rid'].split('_')[1]):len(r['gen']) for r in map(json.loads,open('/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/q179kd1G.jsonl'))}
rows=[];I={};C=[i for i in range(100) if U[i]['stopped'] and len(U[i]['gen'])>=O[i]][:8];assert len(C)==8
for i in C:
    h=U[i]['gen'];g=f'cnt_{i:03d}'
    for a,src in(('E',None),('G',G[i]),('W',V[i])):
        x=json.loads(json.dumps(T0['E' if a=='E' else 'WN8_50']));p=G[i]['prompt_ids'];x.update(rid=f'{g}_300g{a}#1',group=g,prompt_ids=p,hist=h,t_b=len(h),n_end=len(h),seed=G[i]['seed']);m=x['meta']
        for k in('gold','fmt','subject','level','bin'): m.pop(k,None)
        m.update(item=f'counters720c|{i}',idx=i,task='cnt',label='step332',arm='s300g'+a,last=len(p)+len(h),len0=len(h),ref=int(a=='E'))
        if src: m.update(tab=src['meta']['tab'],plan_M=src['meta']['M'],price=src['meta']['price'],by='step 332')
        rows.append(x)
    I[g]=dict(end=O[i],first=G[i]['meta']['tab'][0][0]-len(p),len=len(h))
print(C,I);json.dump(dict({k:v for k,v in B.items() if k!='rows'},mf=24,rows=rows),open(f'{SP}/q179c50V_w332_1.json','x'));json.dump(I,open('../info332w.json','x'))
