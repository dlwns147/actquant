import json,collections,statistics as st
R='/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0028/results/rows/'
d=collections.defaultdict(dict)
for a in ['key_rich','key_lean','fp16']:
    for l in open(R+a+'.jsonl'):
        r=json.loads(l); d[(a,r['layout'])][r['item_id']]=r
for k,v in d.items():
    em=[r['em'] for r in v.values()]; print(k,len(v),'EM%',100*st.mean(em),'lp',st.mean(r['gold_span_lp'] for r in v.values()),'mem',set(r['memory_gib'] for r in v.values()),set(r['config_hash'] for r in v.values()))
for a in ['key_rich','key_lean']:
    rat=[d[(a,'together')][i]['ans_block_range_mean']/d[(a,'apart')][i]['ans_block_range_mean'] for i in d[(a,'native')]]
    ratm=[st.mean(d[(a,'together')][i]['ans_block_maxrange_per_layer'])/st.mean(d[(a,'apart')][i]['ans_block_maxrange_per_layer']) for i in d[(a,'native')]]
    print(a,'exposure mean',st.mean(rat),'median',st.median(rat),'min',min(rat),'max',max(rat),'| maxrange ratio mean',st.mean(ratm))
# disagreements
for lay in ['native','apart','together']:
    c=collections.Counter((d[('key_lean',lay)][i]['em'],d[('key_rich',lay)][i]['em']) for i in d[('key_lean',lay)])
    print(lay,'(lean,rich) counts',dict(c))
