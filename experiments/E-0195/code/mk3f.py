"""step 3b specs: A17 with the sign-pattern 2-bit code. usage mk3f.py SPECS"""
import json, sys
D = sys.argv[1]
for j in range(6):
    d = json.load(open(f'{D}/w17_{j}.json'))
    for r in d['rows']: assert r['meta']['codec'] == 'kvarn' and r['meta']['arm'] == 'A17'; r['meta'].update(codec='signed', arm='A17F'); r['rid'] = r['rid'].replace('A17', 'A17F')
    json.dump(d, open(f'{D}/wf17_{j}.json', 'w')); print(j, len(d['rows']), d['rows'][0]['rid'], d['rows'][0]['meta']['kv'])
