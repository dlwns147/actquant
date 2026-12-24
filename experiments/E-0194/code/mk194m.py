"""mk194m.py: step 55 specs. The 112 F1 texts of step 43; forced text = F1's thinking + the answer written by exact writes (arm ALL, seed 0, right). Exact state + F1's measured loss of old content (LF1a); from </think> on the loss is off in: N none, R0 layers 0-10, R11 11-15, R16 16-23, RB 11-23, XT all -> ansM_{0..3}.json (texts dealt round-robin, all arms of a text together); smoke: ansM_s.json (2 shortest texts)"""
import json
R='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';A=dict(N=[],R0=range(11),R11=range(11,16),R16=range(16,24),RB=range(11,24),XT=range(24));S={r['rid']:r for r in json.load(open(R+'E-0191/specs/ansF1_0.json'))['rows']};T=[]
for g in map(json.loads,open(R+'E-0194/b/ansF1_0.jsonl')):
    if g['meta']['arm']!='ALL': continue
    x=S[g['rid']];h=g['gen'];assert g['stopped'] and h[:x['t_b']]==x['hist'] and h[x['t_b']-1]==248069;T.append([dict(rid=f"{g['group']}_{a}",group=g['group'],prompt_ids=x['prompt_ids'],hist=h,t_b=len(h),kind='Q',klref=None,actions=[],after='forced',seed=1,n_end=len(h),sched=[[1,['stopq@'+','.join(map(str,range(24)))]]],meta=dict(arm=a,off=list(o),t=x['t_b'],cohort=x['meta']['cohort'])) for a,o in A.items()])
T.sort(key=lambda t:len(t[0]['hist']));assert len(T)==112
for i in range(4): json.dump(dict(plan='HX1017',rows=sum(T[i::4],[])),open(R+f'E-0191/specs/ansM_{i}.json','w'))
json.dump(dict(plan='HX1017',rows=sum(T[:2],[])),open(R+'E-0191/specs/ansM_s.json','w'));print(len(T),'texts, tokens',[len(t[0]['hist']) for t in T][::16],'answer tokens at most',max(len(t[0]['hist'])-t[0]['meta']['t'] for t in T))
