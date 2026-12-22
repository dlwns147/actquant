"""mkspecsj.py ARM(fp16|rsr|rsrhx) TAG: stage 3 DBQ / DBR specs (rsrhx: stage 2 RSR specs, plan HX1017) -> specs/j{TAG}_{smoke,00..07}.json (same items, seeds, caps). cwd D/E-0190"""
import sys, json
arm, tag = sys.argv[1:]
for c in ['smoke'] + [f'{i:02d}' for i in range(8)]:
    s = json.load(open(f'specs/{dict(fp16="s3DBQ", rsr="s3DBR", rsrhx="s2RSR")[arm]}_{c}.json'))
    assert s['plan'] == ('HX1017' if arm == 'rsrhx' else 'DB7')
    for x in s['rows']:
        x['rid'] = x['group'] + '_' + tag; x['meta']['arm'] = tag
        if arm == 'fp16': x['kind'] = 'F'; assert not x['sched'] and not x['actions']
    json.dump(s, open(f'specs/j{tag}_{c}.json', 'w'))
