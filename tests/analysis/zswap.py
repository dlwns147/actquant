# additive own-J price (sum of own single-module J marginals vs FP16) on the 6 benchmark-measured Qwen3 swap directions
import json,glob,numpy as np
S=json.load(open(glob.glob('save/search/mckp/261116*_Qwen3-8B_wbits-eff_kvbits_*_jsd_gov_report_128sample*/iter_mckp.stats')[0]))
def price(a):
    tot=0.
    for ax in S['marginals']:
        for mo in ax['modules']:
            if mo['kind']=='w':
                n,l=mo['loc']; o=a['q']['w'][n][l]; tot+=mo['d_ref']+(0 if o==mo['ref'] else mo['d'][mo['options'].index(o)])
            else:
                t='k' if mo['kind']=='ke' else 'v'; l=mo['loc']; o=[list(a['q'][t][l]),a['p'][t][l]]; ref=[list(mo['ref'][0]),mo['ref'][1]]
                opts=[[list(x[0]),x[1]] for x in mo['options']]; tot+=mo['d_ref']+(0 if o==ref else (mo['d'][opts.index(o)] if o in opts else 0))
    return tot
C={c['id']:price(c['arch']) for c in json.load(open('../twin/margJ3_plan_Qwen3-8B.json'))['configs']}
D=[('mlpx:4.750:down','mlpx:4.750:SR'),('mlpx:4.750:early','mlpx:4.750:SR'),('mlpx:4.750:knap','mlpx:4.750:SR'),('w5:mlp','w5:S0'),('w5:mid','w5:S0'),('w5:knap','w5:S0')]
res=[(s,round(100*(C[s]/C[b]-1),1),C[s]<C[b]) for s,b in D]; print('Z right',sum(r[2] for r in res),'/6',res)
