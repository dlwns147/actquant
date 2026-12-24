import json,collections,re
R='/data-store1/leesangjun/SSD/SJ/actquant_rloop/'
P=lambda d,a:{u['id']:u for u in map(json.loads,open(R+d+f'/pu_{a}_zebra.jsonl'))};W=lambda d,a:{u['id']:u for u in map(json.loads,open(R+d+f'/rows_{a}_zebra.jsonl'))}
h,r=P('E-0194/b/results','HF'),P('E-0190/results/s2','RSR');H,Q=W('E-0194/b/results','HF'),W('E-0190/results/s2','RSR')
U=[k for k in h if h[k]['value']==0 and not h[k]['hit_cap'] and h[k].get('parsed') is False];print('unparsed',len(U),'of which RSR right',sum(r[k]['value']>0 for k in U));print(list(H[U[0]].keys()),{k:v for k,v in h[U[0]].items() if len(str(v))<200})
ans=lambda t:t.split('</think>')[-1];c=collections.Counter()
for k in U:
    a=ans(H[k]['text']);c['no </think>' if '</think>' not in H[k]['text'] else 'json block' if '```json' in a else 'brace' if '{' in a else 'table' if '|' in a else 'prose']+=1
print(c);print('GOLD',str(H[U[0]]['gold'])[:400])
print('--- RSR answer, right:',ans(Q[U[0]]['text'])[:500])
for k in U[:5]: print('=====',k,'tokens',H[k]['n_gen'],'\n',ans(H[k]['text'])[:650].replace('\n\n','\n'),'\n ... END:',H[k]['text'][-150:])
