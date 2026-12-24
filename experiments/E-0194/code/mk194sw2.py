"""mk194sw2.py THINK CHUNK...: switch specs of one finished chunk of thinking texts (THINK = F1u2: step 61b; bfz_F1u: fresh items). Same rows as mk194k2.py + mk194sw.py would give: texts that reach </think>, end rule (a text stopped before </think>: its end token becomes </think>), seed of the item + 7,000,000, B from t_b, cap 16,384 -> E-0191/specs/ansW_{THINK}_{CHUNK}.json. Cut texts keep their row"""
import json,sys
TH=sys.argv[1];R='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';TE=248069;sp=TH if TH.startswith('bfz') else 'b'+TH
def rows(S,G,why=None):
    o=[];c=e=0
    for r in G:
        s=S[r['group']];g=r['gen'];assert r['seed']==s['seed'] and r['prompt_ids']==s['prompt_ids']
        if TE in g: t=g.index(TE)+1;h=g[:t]
        elif r['stopped']: h=g[:-1]+[TE];t=len(h);e+=1;assert g[-1] in(248046,248044),g[-1]
        else: c+=1;continue
        if t>=16384: c+=1;continue
        x=json.loads(json.dumps(s));x.update(rid=r['group']+'_Wb',hist=h,t_b=t,seed=s['seed']+7000000,sched=[[1,['rsr']],[t,['toB']]],actions=[],after='free',n_end=16384);x['meta'].update(arm='W',t=t);o.append(x)
    return sorted(o,key=lambda x:(len(x['hist']),x['rid'])),c,e
if __name__=='__main__':
    for k in sys.argv[2:]:
        S={r['group']:r for r in json.load(open(R+f'E-0191/specs/{sp}_{k}.json'))['rows']};G=[json.loads(l) for l in open(R+f'E-0194/b/{TH}_{k}.jsonl')];assert len(S)==len(G)
        o,c,e=rows(S,G);json.dump(dict(plan='F1',rows=o),open(R+f'E-0191/specs/ansW_{TH}_{k}.json','w'));print(TH,k,len(G),'texts; closed',len(o),'of them early end',e,'cut',c)
