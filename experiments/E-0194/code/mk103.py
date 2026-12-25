"""mk103.py [dry]: step 103, the joint panel (container, CPU): frozen draw of 20 plans, constants, specs. dry: print the draw only (needs numpy).
Draw: numpy default_rng(103), 20 of the 48 (state plan, KV choice) pairs without replacement, drawn again from the same generator until every state plan is there >= 2 times and every KV choice >= 3 times.
Constants of every plan, the 7.0 MB plans too, from the uniform maps U{w}u_cmp (= what price103 uses, P75_const 'h') -> E-0191/out/coef/P103_PLAN_cmp.npz; an existing file is never written over (must be equal). Plan files are the existing ones.
Specs E-0191/specs: n103_PLAN[_i] (rows E, F per text, then one lane per text and KV choice; at most ROWS rows, otherwise the texts are split); n103_s smoke (HX1017, 2 texts of unequal prompts to 1,536 tokens, s 512 and 1,024, every KV choice + the null lane),
 n103_t: the same switches as rows of their own for dyn106.py (another driver, no copying of rows), n103_a: the smoke rows to 640 tokens for the attention check without graph"""
import sys,json,os,numpy as np
A='/SSD/actquant_rloop/';SD=A+'E-0191/specs/';CD=A+'E-0191/out/coef/';W=(2,3,4,6,8);ROWS=160;S_=[2048,4096,6144];HOR=2048;NEVER=1<<30
PL=dict(HX1017='E-0183/plans/HX1017.pt',A2='E-0194/A2.pt',DB7='E-0189/plans/DB7.pt',S59b='E-0194/S59b.pt',G59b='E-0194/G59b.pt',U2='E-0194/U2.pt',U3='E-0194/U3.pt',U4='E-0194/U4.pt')
KV={'none':[],'all':[[q,r] for q in range(8) for r in 'KV'],'L1-4':[[q,r] for q in range(4) for r in 'KV'],'L5-8':[[q,r] for q in range(4,8) for r in 'KV'],'K':[[q,'K'] for q in range(8)],'V':[[q,'V'] for q in range(8)]}
def draw():
    g=np.random.default_rng(103);n=0
    while 1:
        n+=1;x=g.choice(48,20,replace=False);a,b=x//6,x%6
        if np.bincount(a,minlength=8).min()>=2 and np.bincount(b,minlength=6).min()>=3: return {p:[k for j,k in enumerate(KV) if i*6+j in x] for i,p in enumerate(PL)},n
def main():
    D,n=draw();print(f'draw {n} of default_rng(103):',sum(map(len,D.values())),'pairs');[print(f'  {p:7s}',', '.join(k)) for p,k in D.items()];print('  KV choices',{k:sum(k in v for v in D.values()) for k in KV})
    if sys.argv[1:]==['dry']: return
    import torch
    U={w:np.load(CD+f'U{w}u_cmp.npz') for w in W};z=np.load(CD+'P75_const.npz');assert all(np.array_equal(z['h'][i][...,q],U[w][k].astype(np.float32)) for i,w in enumerate(W) for q,k in enumerate(('ah','bh','ch'))),'the prices use other constants';w0=None
    def save(f,d):
        if os.path.exists(f): y=np.load(f);assert set(y.files)==set(d) and all(np.array_equal(y[k],d[k]) for k in d),('exists and differs',f);return
        np.savez(f,**d)
    for p,f in PL.items():
        q=torch.load(A+f,map_location='cpu',weights_only=False)['plan'];b=np.stack([np.asarray(q[j][0]) for j in sorted(q)]).astype(int);wt=np.stack([np.asarray(q[j][1],dtype=np.float32) for j in sorted(q)]);assert b.shape==(24,32) and set(b.ravel())<=set(W) and np.array_equal(wt,z['w']),(p,'widths or fit weights')
        c={x:sum(np.where(b==w,U[w][x],0) for w in W).astype(np.float32) for x in('ah','bh','ch')};save(CD+f'P103_{p}_cmp.npz',dict(c,kap=.5,tau=.05,plan=p));B=sum(int(v)*2048+256+(1024 if v==2 else 256) for v in b.ravel())+8*264*768+96;print(p,'widths',dict(zip(*[u.tolist() for u in np.unique(b,return_counts=True)])),'state bytes',B)
        old={'S59b':'S59b','G59b':'G59b','U2':'U2u','U3':'U3u','U4':'U4u'}.get(p)
        if old: y=np.load(CD+old+'_cmp.npz');assert all(np.array_equal(y[x].astype(np.float32),c[x]) for x in c),(p,'not the constants on file')
    T={}
    for i in(0,1):
        for x in json.load(open(SD+f'r104_{i}.json'))['rows']:
            if x['meta']['arm']=='E': T[x['group']]=x
    assert len(T)==32 and all(len(x['prompt_ids'])+len(x['hist'])==8193 and len(x['prompt_ids'])<=S_[0]-256 for x in T.values());G=sorted(T);tiny=json.load(open(SD+'r104_s.json'))['rows'][0]
    def row(x,lane,kv,end,null=0,**m): k=end-len(x['prompt_ids'])+1;return dict(rid=f"{x['group']}_{lane}",group=x['group'],prompt_ids=x['prompt_ids'],hist=x['hist'][:k],kind='Q',t_b=k,actions=[],after='forced',seed=x['seed'],n_end=k,klref=None,sched=[[1,['exact']],[NEVER,['rsr']]],meta=dict(lane=lane,kv=kv,null=null,task=x['meta']['task'],item=x['meta']['item'],**m))
    def spec(n,p,X,ks,s,hor,end,null=0):
        R=[row(x,l,[],end) for l in 'EF' for x in X]+([row(x,'null',[],end,1) for x in X] if null else [])+[row(x,k,KV[k],end) for k in ks for x in X];json.dump(dict(plan=p,cmp='P103_'+p,s=s,hor=hor,end=end,rows=R),open(SD+n+'.json','w'));print(n,len(R),'rows');return R
    for p,ks in D.items():
        m=max(1,-(-32*(2+len(ks))//ROWS));[spec(f'n103_{p}'+(f'_{i}' if m>1 else ''),p,[T[g] for g in G[i::m]],ks,S_,HOR,8192) for i in range(m)]
    two=[tiny,next(T[g] for g in G if g!=tiny['group'] and len(T[g]['prompt_ids'])<=256 and len(T[g]['prompt_ids'])!=len(tiny['prompt_ids']))];print('smoke texts',[(x['group'],len(x['prompt_ids'])) for x in two]);spec('n103_s','HX1017',two,list(KV),[512,1024],512,1536,1);spec('n103_a','HX1017',[tiny],list(KV),[512],128,640,1);far=1<<20;o=[]
    for x in two:
      for s in(512,1024):
        for k,kv in(('none',3),('all',[s]*8),('L1-4',[s]*4+[far]*4),('L5-8',[far]*4+[s]*4)): o.append(dict(row(x,k,[],1536),rid=f"{x['group']}_{k}@{s}",meta=dict(sw=s,kv=kv,M=1<<40,lane=k,s=s)))
      o.append(dict(row(x,'F',[],1536),rid=x['group']+'_F',meta=dict(sw=far,kv=3,M=1<<40,lane='F',s=0)))
    json.dump(dict(plan='HX1017',cmp='P103_HX1017',rows=o),open(SD+'n103_t.json','w'));print('n103_t',len(o),'rows')
if __name__=='__main__': main()
