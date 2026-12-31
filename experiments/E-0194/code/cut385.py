"""cut385.py ARM.. (host): steps 385, 386 at 8K .50: right before Op's jump of slow heads to 3 bit (p186: first table token with 81 or more of the 222 heads of half life >= 64 at 3 bit), after it, and paired arm - Op, arm - Og; 95 %, items with both seeds"""
import json,sys,numpy as np,mk179 as K9
B='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/side_q179u50';H=np.load('/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/feat217.npz')['half']>=64;g=np.random.default_rng(0)
J={}
for k in '01':
    for x in json.load(open(f'{K9.SP}/q179u50Op{k}.json'))['rows']:
        w=np.full(768,8);p=len(x['prompt_ids'])
        for n,e in x['meta']['tab']:
            for v,h in e.get('m',[]): w[h]=v
            if (w[H]==3).sum()>=81: J.setdefault((x['meta']['idx'],p),n-p);break
R={a:json.load(open(B+a+'.json'))['rows'] for a in ['Op','Og']+sys.argv[1:]};ks=list(R['Op']);q={p:n for (_,p),n in J.items()};L=np.array([q[R['Op'][k]['p']] for k in ks]);print('jump at new token, median',np.median(L))
it=[k.split('#')[0] for k in ks];U=sorted(set(it));ix=np.array([U.index(i) for i in it]);W=g.multinomial(len(U),[1/len(U)]*len(U),10000)
f=lambda a:(np.array([R[a][k]['right'] for k in ks]),np.array([R[a][k]['right']*(R[a][k]['n']<=l) for k,l in zip(ks,L)]))
def c(d): s=np.bincount(ix,d)/2;return '%+.1f [%.1f, %.1f]'%(100*s.mean(),*np.percentile(100*W@s/len(U),[2.5,97.5]))
for a in R: r,e=f(a);print(a,'right',int(r.sum()),'before the jump',int(e.sum()))
for a in sys.argv[1:]:
    for b in('Op','Og'): print(a,'-',b,'| all',c(f(a)[0]-f(b)[0]),'| before the jump',c(f(a)[1]-f(b)[1]))
