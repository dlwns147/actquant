# AXIS PRICES AT DECISION POINTS (PROJECT.md 4b, b_elX = E_i[phi(z_i) a_ilX]): S0 + 8 single-axis -1 moves per budget.
import json, csv, os, sys, types, copy, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); os.chdir('/home1/leesangjun/SJ/actquant/search'); sys.path.insert(0, '.')
from utils.func import get_net_info
T='awq_kivi_think_w234k234v234_g128r128_sk8_t16384'
ATT=['self_attn.q_proj','self_attn.k_proj','self_attn.v_proj','self_attn.o_proj']; MLP=['mlp.gate_proj','mlp.up_proj','mlp.down_proj']
for m,cf_,src,idxs in [('Qwen3-8B','qwen3','propSW_plan_Qwen3-8B.json',[3,6]),('Llama-3.1-8B-Instruct','llama','propSWL_plan_Llama-3.1-8B-Instruct.json',[1,5])]:
    cfg=json.load(open(f'config/{cf_}.json'))[m]; mem=lambda a: get_net_info(a,cfg,{'w':128,'k':128,'v':128},n_token=16384,residual_length=128,attn_sink=8)['memory']/2**30
    S0=list(csv.DictReader(open(f'save/awq_table/2611030000_{m}_{T}_p2sel_moo4_keep/archs.csv'))); cf=[]; meta={}
    for si in idxs:
        s=json.loads(S0[si]['arch_json']); b=S0[si]['budget']; L=len(s['q']['w']['mlp.up_proj']); th=[list(range(0,L//3)),list(range(L//3,2*L//3)),list(range(2*L//3,L))]
        rg=np.random.default_rng(si); m0=mem(s); cf.append(dict(id=f'S0:{b}',arch=s))
        for g,G in (('attn',ATT),('mlp',MLP)):
            for t in range(3):
                a=copy.deepcopy(s); w=a['q']['w']; n=0
                for mod in G:
                    el=[l for l in th[t] if w[mod][l]>2]; rg.shuffle(el)
                    for l in el[:2]: w[mod][l]-=1; n+=1
                cf.append(dict(id=f'dn:{b}:{g}_{"EML"[t]}',arch=a)); meta[f'dn:{b}:{g}_{"EML"[t]}']=dict(n=n,dmem=mem(a)-m0)
        for kv in ('k','v'):
            a=copy.deepcopy(s); el=[l for l in range(L) if a['q'][kv][l][0]>2]; rg.shuffle(el)
            for l in el[:4]: a['q'][kv][l][0]-=1
            cf.append(dict(id=f'dn:{b}:{kv.upper()}',arch=a)); meta[f'dn:{b}:{kv.upper()}']=dict(n=min(4,len(el)),dmem=mem(a)-m0)
    p=json.load(open('../twin/benchtok_plan_Qwen3-8B.json')); s_=json.load(open('../twin/'+src))
    p.update(protocol=s_['protocol'],reference=s_['reference'],configs=cf,out=f'save/awq_table/2611191600_axprice/{m}',gen_cap=16,no_states=True,gov=0,
             longbench={'qasper':30,'trec':20,'triviaqa':20,'samsum':20,'qmsum':15,'lcc':20},helmet={'json_kv':30,'kilt_nq':20,'msmarco_rerank_psg':20,'icl_trec_coarse':20,'icl_banking77':20})
    json.dump(p,open(f'../twin/axprice_plan_{m}.json','w')); json.dump(meta,open(f'/home1/leesangjun/SJ/actquant/search/tests/analysis/axprice_meta_{m}.json','w'))
    print(m,len(cf),{k:(v['n'],round(v['dmem'],4)) for k,v in list(meta.items())[:9]})
