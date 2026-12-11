import json,sys
R='/login2-data/leesangjun/SJ/actquant/search/save/awq_table/bo3/'
for d in ['Llama-3.1-8B-Instruct_eps_moo4_keep','Qwen3-8B_elites_genome']:
    H=json.load(open(R+d+'/iter_history.json')); S=json.load(open(R+d+'/iter_200.stats'))
    print(d, type(H), len(H), list(H)[:5], list(H)[-3:])
    k=list(H)[0]; print(' H[k]', {kk:(str(v)[:150]) for kk,v in H[k].items()} if isinstance(H[k],dict) else str(H[k])[:300])
    k=list(H)[-1]; print(' H[last]', {kk:(str(v)[:150]) for kk,v in H[k].items()} if isinstance(H[k],dict) else str(H[k])[:300])
    print(' S keys', list(S.keys()))
    for kk,v in S.items():
        if kk!='archive': print('  ',kk,str(v)[:300])
    A=S['archive']; print(' N',len(A),'entry len',len(A[0]), [str(x)[:100] for x in A[0][1:]])
    a=A[0][0]; print(' arch keys',list(a), {k:list(v) if isinstance(v,dict) else str(v)[:80] for k,v in a.items()})
    print(' arch', json.dumps(a)[:1500])
    print(' last arch', json.dumps(A[-1][0])[:600], A[-1][1:])
cf=json.load(open('config/llama.json')); print('llama cfg keys', list(cf)); 
for k in cf: print(k, list(cf[k]) if isinstance(cf[k],dict) else cf[k])
cq=json.load(open('config/qwen3.json')); print('qwen keys', list(cq))
