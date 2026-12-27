"""mk153u.py spec|law (host): step 153, law on UNUSED texts (partner p80, p81; rule frozen in plan.md 12-27 14:2x). spec: 16 exact-state texts (src EE of own_*.json, first 1,392 tokens, as the law texts) whose prompt is in no law spec, all 12 there are, and 4 HX1017-state texts (src RSR) drawn with seed 153 -> s153lA2ru (A2 + A2r2), s153lA2rg (U8 + U8a), both under A2F's loss. law: verdict MATCHED WRITES if mean |b|, |c| difference over the 187 heads <= .03 each and signed means too"""
import sys,json,glob,random,numpy as np
import mk153 as M;Q=M.Q;R,E,CO=M.R,M.E,M.CO
if sys.argv[1]=='spec':
    d=json.load(open(R+'s149lg.json'))['rows'];used=set()
    for f in glob.glob(R+'*.json'):
        n=f.split('/')[-1][:-5]
        if n not in('s153lA2ru','s153lA2rg') and (n[:3] in('s14','s15','law') or 'law' in n or 'brn' in n):
            z=json.load(open(f));used|={x.get('group') for x in z.get('rows',[]) if x.get('meta',{}).get('inj')} if isinstance(z,dict) else set()
    used|={x['group'] for x in d};S={}
    for f in sorted(glob.glob(R+'own_[0-9]*.json')):
        for x in json.load(open(f))['rows']:
            if x['meta'].get('src') in('EE','RSR') and len(x['hist'])>=1392 and x['group'] not in used: S.setdefault((x['meta']['src'],x['group']),x)
    e=sorted(t for q,t in S if q=='EE');w=sorted(t for q,t in S if q=='RSR' and t not in e);print(len(used),'groups in law specs; free: exact-state',len(e),', HX1017',len(w));S={t:S[('EE',t)] if t in e else S[('RSR',t)] for t in e+w};g=sorted(e[:16]+random.Random(153).sample(w,max(0,16-len(e))));rows=[]
    for t in g:
        for i,a in enumerate('PTX'): rows.append(dict(d[i],rid=f'{t}_{a}',group=t,prompt_ids=S[t]['prompt_ids'],hist=S[t]['hist'][:1392],meta=dict(d[i]['meta'],arm=a,text=t)))
    assert len(rows)==48 and all(set(x)==set(d[0]) for x in rows)
    for n,p,c in(('s153lA2ru','A2','A2r2'),('s153lA2rg','U8','U8a')): json.dump(dict(plan=p,cmp=c,rows=rows),open(R+n+'.json','w'));print(n,p,c,48)
    print(g)
else:
    r,g=M.grams('s153lA2ru','s153lA2rg');S=np.load(CO+'RES78.npz')['A2F']<0;D=(Q.fit(r)[0]-Q.fit(g)[0]);d=D[S];h=[tuple(x) for x in np.argwhere(S)];k=h.index((12,20));o=np.arange(len(d))!=k;ok=True
    for i,n in((1,'b'),(2,'c')): m,a=d[:,i].mean(),np.abs(d[:,i]).mean();ok&=abs(m)<=.03 and a<=.03;print(f'{n}: signed mean {m:+.4f}, mean absolute {a:.4f} (limit .03 each); without head (12,20) {np.abs(d[o,i]).mean():.4f}, that head {d[k,i]:+.3f}; heads over .03: {int((np.abs(d[:,i])>.03).sum())} of {len(d)}')
    print('a: mean absolute',round(float(np.abs(d[:,0]).mean()),4));print('UNUSED-TEXT LAW:','MATCHED WRITES' if ok else 'NOT SHOWN TO BE MATCHED')
