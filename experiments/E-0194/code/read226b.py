import json,numpy as np
B='/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0194/b/results/';d=json.load(open(B+'tok226b.json'));A=['hR','hA','hW','hG','hD','hV','hC','hF'];rg=np.random.default_rng(226)
for t in('zebra','math'):
    print('##',t);I=sorted({x['rid'] for x in d if x['task']==t});R={(x['arm'],x['rid'],x['sd']):x for x in d}
    for a in A:
        v=[x for x in d if x['arm']==a and x['task']==t];df=[]
        for i in I:
            q=[R[a,i,s]['e2']-R['hR',i,s]['e2'] for s in '12' if R[a,i,s]['e2'] is not None and R['hR',i,s]['e2'] is not None]
            if q: df.append(np.mean(q))
        df=np.array(df);b=df[rg.integers(0,len(df),(4000,len(df)))].mean(1);k=np.array([x['k'] for x in v]).sum(0)
        print(a,'entropy first 2,048, minus nothing lowered %+.3f [%+.3f, %+.3f]'%(df.mean(),*np.percentile(b,[2.5,97.5])),'| entropy: other %.3f digit %.3f value %.3f line start %.3f'%tuple(k[:,1]/np.maximum(1,k[:,0])),'| >1 nat %.1f%% p<.5 %.1f%%'%(100*np.mean([x['hi'] for x in v if x['hi'] is not None]),100*np.mean([x['lowp'] for x in v if x['lowp'] is not None])),end='')
        c=[x for x in v if x['after']]
        if t=='zebra':
            w=[x for x in c if x['tot']>=x['cells']];print(' | closed',len(c),'whole answer',len(w),'all right %.0f%%'%(100*np.mean([x['ok']==x['cells'] for x in w]) if w else 0),'cells right %.0f%%'%(100*sum(x['ok'] for x in w)/max(1,sum(x['tot'] for x in w))),'thinking\'s last claims right %.0f%%'%(100*np.mean([x['th'] for x in c])),'all right in thinking %.0f%%'%(100*np.mean([x['th']==1 for x in c])),'tokens after close, median %.0f'%np.median([x['after'] for x in c]))
        else: print(' | closed',len(c),'tokens after close %.0f'%np.median([x['after'] for x in c]))
