"""read426v.py = read426.py at 16K, Og - Op only, pooled with 8K Og - Op (items resampled inside length): GO needs the pooled agreement and the pooled right both above 0 with their intervals; otherwise PARKED. Written before any 16K output. read426.py score | right   (host). FROZEN 01-02 04:1x, before any output of step 426 (mk426.py).
VOID (an arm) if a text's forced tokens were not kept, a text ended by full memory, or log q on the forced tokens is not the original run's (fewer than 95 % of tokens within .05 nat; told if not recorded there).
SCORE, no labels: R = 100 x share of items whose two draws give the same readable answer after the common deadline (agree425b's box / grid); two failures never count as agreement. Beside: items all of whose answers (both arms) are readable; unreadable share; Oz - Og = room.
RIGHT (diagnostic only, run after the score is on file): the grader of the side_ files on the same answers.
Pairs Og - Op, Og - Of, 8K .50. Items resampled together for all arms, 10,000 draws, 95 %.
GO (the cut price by loss of agreement is compared with published work, then tried on units): both pairs > 0, their mean's interval above 0, AND the mean of the same pairs in right above 0 with its interval.
KILLED: the mean or either pair of R below 0 with its interval. OTHERWISE OPEN: the same at 16K once, then parked.
Codex: agreement is lost by narrowing = Og above both in R and right. Finishing explains everything = about 0 in both. Reading limit: one sampled answer a text, not greedy; L by the earliest of eight draws; items whose L lies before the first cut are left out (42 of 200)."""
import json,sys,os,numpy as np,mkfa320 as F
B=F.B;SP=F.SP
a=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'agree244.py')).read();i=a.index('def box');ns={};exec('import json,re\n'+a[i:a.index('\nN={}',i)],ns);box,grid=ns['box'],ns['grid']
ARMS=('Og','Op');PAIRS=(('Og','Op'),)
def load():
    T=F.tok();A={};O={}
    for x in ARMS:
        for s in '01':
            n=f'q179v50{x}{s}';S={r['rid']:r for r in json.load(open(f'{SP}{n}f.json'))['rows']};Q={q['rid']:q for q in F.lines(f'{B}{n}f.jsonl')};P={q['rid']:q for q in F.lines(f'{B}{n}.jsonl')};assert set(Q)==set(S);e=[];un=0
            for k,r in S.items():
                q=Q[k];h=r['t_b'];assert q['gen'][:h]==r['hist'],('forced text not kept',k);assert q['stopped'] or len(q['gen'])==r['n_end'],('ended by memory',k)
                L=r['meta']['fa'];u=np.array([v[0] for v in q['st'][:L-1]]) if len(q['st'])>=h-1 and q.get('stat_from',0)==0 else None
                if u is not None: e.append(np.abs(u-np.array([v[0] for v in P[k[:-5]]['st'][:L-1]])))
                t=r['meta']['task'];g=(box if t=='math' else grid)(T.decode(q['gen'][h:]));un+=g is None;A[x,s,r['meta']['item'],t]=g;O[x,s,r['meta']['item'],t]=q['gen'][h:]
            if e: e=np.concatenate(e);print(f'{n}: replay within .05 nat {100*np.mean(e<.05):.2f} % of {len(e)} tokens, mean |d| {e.mean():.4f}',end='')
            else: print(f'{n}: replay log q not recorded',end='')
            print(f' | unreadable {un} of {len(S)}')
    return A,O
def table(V,I,name):
    M={x:np.array([V[x][i] for i in I],float)*100 for x in V};g=np.random.default_rng(426).integers(0,len(I),(10000,len(I)));o={}
    print(name,f'({len(I)} items)',{x:round(m.mean(),1) for x,m in M.items()})
    def say(t,d): b=d[g].mean(1);c=np.percentile(b,(2.5,97.5));print(f'   {t}: {d.mean():+.1f} [{c[0]:.1f}, {c[1]:.1f}]');o[t]=(d.mean(),*c)
    D=[M[a]-M[b] for a,b in PAIRS]
    for (a,b),d in zip(PAIRS,D): say(f'{a} - {b}',d)
    say('mean of the two',sum(D)/len(D));np.save(f'../d426v_{name.split()[0]}.npy',D[0]) if name in('AGREEMENT','RIGHT (diagnostic)') else None;return o
if __name__=='__main__':
    A,O=load();I=sorted({k[2:] for k in A})
    if sys.argv[1]=='score':
        R={x:{i:A[(x,'0')+i] is not None and A[(x,'0')+i]==A[(x,'1')+i] for i in I} for x in ARMS};o=dict(all=table(R,I,'AGREEMENT'))
        for t in('math','zebra'): table(R,[i for i in I if i[1]==t],'AGREEMENT '+t)
        J=[i for i in I if all(A[(x,s)+i] is not None for x in('Og','Op') for s in '01')];table(R,J,'AGREEMENT, all readable')
        with open('../score426v.json','x') as f: json.dump(o,f)
        T=F.tok()
        with open(B+'rows_426v.jsonl','x') as f: f.writelines(json.dumps(dict(id='|'.join([x,s,i,t]),task=t,text='</think>\n\n'+T.decode(g)))+'\n' for (x,s,i,t),g in O.items())
    else:
        S={q['id']:q['value']>0 for q in json.load(open(B+'score_426v.json'))};V={x:{i:(S['|'.join([x,'0',*i])]+S['|'.join([x,'1',*i])])/2 for i in I} for x in ARMS};r=table(V,I,'RIGHT (diagnostic)');a=json.load(open('../score426v.json'))['all'];m='mean of the two'
        for t in('math','zebra'): table(V,[i for i in I if i[1]==t],'RIGHT '+t)
        import read426 as U
        A,O=U.load();I=sorted({k[2:] for k in A});S={q['id']:q['value']>0 for q in json.load(open(B+'score_426.json'))}
        ag=lambda x,i:float(A[(x,'0')+i] is not None and A[(x,'0')+i]==A[(x,'1')+i]);ri=lambda x,i:(S['|'.join([x,'0',*i])]+S['|'.join([x,'1',*i])])/2
        g=np.random.default_rng(426);ok=[]
        for n,f in(('AGREEMENT',ag),('RIGHT',ri)):
            u=100*np.array([f('Og',i)-f('Op',i) for i in I]);v=np.load(f'../d426v_{n}.npy');b=(u[g.integers(0,len(u),(10000,len(u)))].mean(1)+v[g.integers(0,len(v),(10000,len(v)))].mean(1))/2;c=np.percentile(b,(2.5,97.5));ok.append(c[0]>0);print(f'POOLED 8K + 16K, Og - Op, {n}: {(u.mean()+v.mean())/2:+.1f} [{c[0]:.1f}, {c[1]:.1f}]')
        print('VERDICT','GO' if all(ok) else 'PARKED')
