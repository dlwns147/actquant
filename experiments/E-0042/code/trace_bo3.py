# Checks recorded bo3 / stage-1 KV run settings and archive genomes for any per-head term.
import json, glob, os, sys
S = '/login2-data/leesangjun/SJ/actquant/search/'
files = {'bo3': S+'save/awq_table/bo3/Qwen3-8B_eps_moo4_keep/iter_200.stats',
         'kv_pool_rescored': S+'save/awq_table/rescored/2611080530_Qwen3-8B_kv_gjsdlog_keep/iter_0.stats'}
st1 = sorted(glob.glob(S+'save/search/think/2611071650_Qwen3-8B_eff_kvbits*/iter_*.stats'), key=lambda p: int(p.split('iter_')[-1].split('.')[0]))
files['kv_stage1'] = st1[-1]
out = {}
for k, f in files.items():
    s = json.load(open(f)); a = s['archive']
    proto = s.get('protocol'); proto = proto if isinstance(proto, dict) else {}
    es = s.get('elite_search', {})
    out[k] = dict(file=f.replace(S, ''), n_archive=len(a),
        arch_top_keys=sorted({kk for e in a for kk in e[0].keys()}),
        n_with_head_key_h=sum('h' in e[0] for e in a),
        v_len_set=sorted({len(e[0]['q']['v']) for e in a}),
        route_fisher_protocol=proto.get('route_fisher'), route_fisher_elite=es.get('route_fisher'),
        value=proto.get('value'), metric=proto.get('metric'), loss_func=proto.get('loss_func'),
        note=s.get('note'))
print(json.dumps(out, indent=1))
