"""tail114b.py (records only): (1) which plan, constants and widths the deployed arm KI really used; (2) I7 / HX1017 damage by tokens since the switch, step 110's records"""
import json,os,glob,numpy as np,torch
A='/SSD/actquant_rloop/';SD=A+'E-0191/specs/'
for f in sorted(glob.glob(SD+'bd9K[IUB8]_00.json')+glob.glob(SD+'bd7KB_00.json')+glob.glob(SD+'n110_I7.json')+glob.glob(SD+'n110_HX1017.json')+glob.glob(SD+'d109x_KI*.json')+glob.glob(SD+'d109_KI_0.json')+glob.glob(SD+'bd13P*_00.json')):
    d=json.load(open(f));r=d['rows'][0];print(os.path.basename(f),{k:v for k,v in d.items() if k!='rows' and not isinstance(v,(list,dict))},'sched',r.get('sched'),'t_b',r['t_b'],'after',r['after'],'prompt',len(r['prompt_ids']))
b_=lambda f:(lambda q:np.stack([np.asarray(q[j][0]) for j in sorted(q)]).astype(int))(torch.load(f,map_location='cpu',weights_only=False)['plan'])
for p in('I7','G7','G8'):
    q=torch.load(A+f'E-0194/{p}.pt',map_location='cpu',weights_only=False);b=b_(A+f'E-0194/{p}.pt');print(p,'keys',list(q),{k:(v if not isinstance(v,(dict,list)) and not hasattr(v,'shape') else type(v).__name__) for k,v in q.items() if k!='plan'},'bits',b.sum(1).tolist())
c=lambda n:np.load(A+f'E-0191/out/coef/{n}_cmp.npz')
a,h=c('P110_I7'),c('P103_HX1017');print('constants',{k:(float(np.abs(a[k]).mean()),float(np.abs(h[k]).mean())) for k in('ah','bh','ch')},list(a),list(h))
R=A+'E-0194/b/n110_%s.jsonl.n103.npz';K={}
for p in('I7','HX1017','G7','A2','U4S','H7','G8'):
    z=np.load(R%p);t=[str(x) for x in z['texts']];r=[[str(x) for x in z['rids']].index(f'{g}_none') for g in sorted(t)];K[p]=z['kl'][r].astype(float)
e=[0,16,64,128,256,512,768,1024,1536,2048];print('tokens since the switch | KL x 1000')
for i,j in zip(e,e[1:]):
    m={p:np.concatenate([K[p][:,s+i:s+j] for s in(2048,4096,6144)],1).mean() for p in K};print(f'{i:5d}-{j:5d}',{p:round(1e3*v,1) for p,v in m.items()},'I7 / HX1017 %.2f'%(m['I7']/m['HX1017']))
