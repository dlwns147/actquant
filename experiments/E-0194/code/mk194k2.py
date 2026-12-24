"""mk194k2.py ARM PLAN THINK (= mk194k.py with the thinking of THINK instead of F1; specs ansK_{ARM}{THINK}b_i): step 53 S2, after step 51, second part (only on GO). F1's 634 benchmark texts: those that reach </think> (with the end rule: an early end token is replaced by </think>) read and answered by ARM's codec, cap 16,384, seed of the item + 7,000,000 -> E-0191/specs/ansK_{ARM}b_{0..3}.json. Texts cut while thinking keep F1's row"""
import json,sys
A,P,TH=sys.argv[1:4];R='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';TE=248069;S={r['group']:r for k in range(8) for r in json.load(open(R+f'E-0191/specs/b{TH}_{k:02d}.json'))['rows']};G={r['group']:r for k in range(8) for r in map(json.loads,open(R+f'E-0194/b/{TH}_{k:02d}.jsonl'))};E={r['group']:r['gen'] for r in map(json.loads,open(R+f'E-0194/b/e35_{TH}.jsonl'))};o=[];cut=0
for k,r in sorted(G.items()):
    g=E.get(k,r['gen'])
    if TE not in g: cut+=1;assert not r['stopped'],k;continue
    t=g.index(TE)+1;x=json.loads(json.dumps(S[k]));x.update(rid=f'{k}_{A}b',group=k,hist=g[:t],t_b=t,seed=S[k]['seed']+7000000,sched=[[1,['rsr']]],actions=[],after='free',n_end=16384);x['meta'].update(arm=A,t=t);o.append(x)
o.sort(key=lambda x:len(x['hist']));print(len(G),'texts, closed',len(o),'cut while thinking',cut)
for i in range(4): json.dump(dict(plan=P,rows=o[i::4]),open(R+f'E-0191/specs/ansK_{A}{TH}b_{i}.json','w'))
