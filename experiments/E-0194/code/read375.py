"""read375.py power | NAME [local] (host): step 375, rules frozen in mk375.py; written before any output. NAME = the parts an375_NAME_*.jsonl together. Grades by readan328.py's grade() (kept in an328_375NAME_ARM_couple.score.json); local = no grading: ends, forks, first unlike tokens only (smoke)
power  how many of the step 328 items are alive at the fork of the DS / CS plans (specs an375_*), how often two answers alive there disagree (an328 SP, G2 and four uncompressed samples), standard error and hours by K"""
import json,glob,os,sys,itertools,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';ld=lambda p:[json.loads(l) for l in open(p) if l.endswith('\n')];rng=np.random.default_rng(0)
def ci(y,n=20000): b=y[rng.integers(0,len(y),(n,len(y)))].mean(1);return '%+.1f [%.1f, %.1f]'%(100*y.mean(),*(100*np.percentile(b,[2.5,97.5])))
def need(m,fl,n): return [round((z/3*100)**2*m*fl/n**2,1) for z in(1.96,2.8)]
def power(name='pilot'):
    J=[r for f in sorted(glob.glob(D+f'E-0191/specs/an375_{name}_*.json')) for r in json.load(open(f))['rows']];F={r['id']:(r['fork'],r['plan']['DS']['reach']) for r in J};n=len(F);X={}
    for a in('SP','G2'): s=json.load(open(D+f'E-0194/b/an328_{a}.score.json'));X[a]={q['id']:(q['n'],s[q['id']]) for q in ld(D+f'E-0194/b/an328_{a}.jsonl') if q['id'] in F}
    for i in range(4):
        s=json.load(open(D+'E-0194/b/'+(f'an328_U{i}.score.json' if i else 'gate322_h1r7.score.json')));s={k.split('#')[0]:v for k,v in s.items()};X[f'U{i}']={k:(len(q['gen']),float(s[k]>0 and q['stopped'] and len(q['gen'])<=F[k][1])) for q in ld(D+'E-0194/b/'+(f'gate335_h1r7_{i}' if i else 'gate322_h1r7')+'.jsonl') if (k:=q['rid'].split('#')[0]) in F}
    al={a:np.array([X[a][k][0]>F[k][0]+1 for k in F]) for a in X};R={a:np.array([X[a][k][1] for k in F]) for a in X};v=[((R[a]!=R[b])[al[a]&al[b]].sum(),(al[a]&al[b]).sum()) for a,b in itertools.combinations(X,2)];fl=sum(x for x,_ in v)/sum(y for _,y in v);m=np.mean([al[a].sum() for a in X]);tok=np.mean([sum(min(X[a][k][0],F[k][1])-F[k][0] for k,o in zip(F,al[a]) if o) for a in X]);tr=np.mean([sum(min(X[a][k][0],F[k][0]) for k in F) for a in X])
    print(name,n,'items; alive at the fork',{a:int(x.sum()) for a,x in al.items()},'mean %.1f'%m,'| two answers alive there disagree %.3f'%fl,'| right among alive',{a:round(float(R[a][al[a]].mean()),2) for a in X},'| tokens after the fork, one arm %.0fk, trunks %.0fk'%(tok/1e3,tr/1e3))
    for K in(1,2,4,8,11,16,22): se=100*np.sqrt(m*fl/K)/n;h=lambda a:(tr+tok*K*a)/(21/.065*.9)/3600;print(f'  K {K:2d}: standard error {se:.1f}, 95 % half width {1.96*se:.1f}, seen with 80 % power {2.8*se:.1f} points | GPU-h (21 rows, .065 s a step, 90 % of rows in work) DS CS {h(2):.1f}, with DS\' {h(3):.1f}')
    print('  smallest K for 3 points: 95 % interval, 80 % power',need(m,fl,n))
def main(name,local):
    S=[json.load(open(f)) for f in sorted(glob.glob(D+f'E-0191/specs/an375_{name}_*.json'))];K=S[0]['K'];row={r['id']:r for J in S for r in J['rows']};Q=[q for i in range(len(S)) for q in ld(D+f'E-0194/b/an375_{name}_{i}.jsonl')];T={q['id']:q for q in Q if q.get('arm')=='trunk'};B={(q['id'],q['couple'],q['arm']):q for q in Q if q.get('couple',-1)>=0 and 'arm' in q}
    for i in range(len(S)): print(f'part {i}:',*[l.strip()[:420] for l in open(D+f'E-0191/logs/an375_{name}_{i}.log') if 'CHECK' in l][-1:])
    al=[k for k,q in T.items() if q['reason']=='fork'];arms=sorted({k[2] for k in B},key=['DS','CS',"DS'"].index);miss=[(k,c,a) for k in al for c in range(K) for a in('DS','CS') if (k,c,a) not in B];print(len(row),'items, trunks',len(T),', ended before the fork',len(T)-len(al),'| branches on file',len(B),', missing',len(miss));un=lambda v,z:next((i for i,(p,q) in enumerate(zip(v,z)) if p!=q),None if len(v)==len(z) else min(len(v),len(z)))
    ok=all(any('CHECK PASS' in l for l in open(D+f'E-0191/logs/an375_{name}_{i}.log')) for i in range(len(S)))
    for a in arms[1:]:
        u=[(un(q['tokens'],B[k,c,'DS']['tokens']),q['fork'],q['n']) for (k,c,b),q in B.items() if b==a and (k,c,'DS') in B];d=[x-f for x,f,_ in u if x is not None];print(f'first token unlike DS, {a}: never in {sum(x is None for x,*_ in u)} of {len(u)}; places after the fork: '+(f'min {min(d)}, quartiles {np.percentile(d,[25,50,75]).astype(int).tolist()}' if d else 'none'))
        ok&=not d or min(d)>0                                                     # the fork token is one draw from one set of logits
    print('VALID (rule 0: CHECK PASS in every part, no row differs up to and with the fork token):',ok)
    for a in arms: w=[q for k,q in B.items() if k[2]==a];n=[q['n']-q['fork'] for q in w];print(f"{a:3s} branches {len(w)}: ended {100*np.mean([q['ended'] for q in w]):.1f} %, memory full {100*np.mean([q['reason']=='full' for q in w]):.1f} %, tokens after the fork median {np.median(n):.0f}")
    if S[0]['args']['given'] and ok:
        from tokenizers import Tokenizer;t=Tokenizer.from_file('/data-store1/leesangjun/SSD/huggingface/tiiuae/Falcon-H1R-7B/tokenizer.json');d={}
        for (k,c,a),q in B.items():
            s=''; o=None;g=q['tokens']
            for j in range(len(g)-1,-1,-1):                                        # last </think>: the answer starts behind it
                s=t.decode(g[j:j+8],skip_special_tokens=False)
                if s.startswith('</think>'): o=j+len(t.encode('</think>',add_special_tokens=False).ids);break
            if o is not None and o>q['fork']: l=np.array(q['lp']);d.setdefault((k,a),[]).append((l[o-q['fork']:].sum(),l.sum()))
        I=sorted({k for k,_ in d if (k,'DS') in d and (k,'CS') in d})
        for n,j in(('answer part',0),('all tokens after the fork',1)):
            v={a:np.array([np.mean([x[j] for x in d[k,a]]) for k in I]) for a in arms};print(f'log p, {n}, {len(I)} items: mean',{a:round(float(x.mean()),4) for a,x in v.items()},*[f'| {a} - {b} {ci((v[a]-v[b])/100)} nats' for a,b in(('DS','CS'),("DS'",'DS')) if a in v])
        return
    if local: return
    if not ok or miss: print('NOT READ:','rule 0 is broken' if not ok else 'branches are missing');return
    s_=open('readan328.py').read();sys.argv=['readan328.py','SP'];G=globals();exec(compile(s_[:s_.index("gs=json.load(")],'readan328.py','exec'),G);Z={}
    tr=G['grade'](f'375{name}_trunk',{k:(q['tokens'],q['ended'],q['reason']) for k,q in T.items() if k not in al}) if len(al)<len(T) else {}
    for a in arms:
        for c in range(K):
            O={k:(q['tokens'],q['ended'],q['reason']) for (k,c_,b),q in B.items() if c_==c and b==a}
            if O: Z.update({(k,c,a):v for k,v in G['grade'](f"375{name}_{a.replace(chr(39),'x')}_{c}",O).items()})
    I=list(row);Y={a:np.array([tr[k] if k not in al else np.mean([Z[k,c,a] for c in range(K) if (k,c,a) in Z]) for k in I]) for a in arms};E={a:[q for k,q in B.items() if k[2]==a and q['ended']] for a in arms}
    for a in arms: print(f"{a:3s} right {100*Y[a].mean():.1f} | right among ended branches {100*np.mean([Z[q['id'],q['couple'],a] for q in E[a]]):.1f}")
    print('PRIMARY DS - CS:',ci(Y['DS']-Y['CS']),'points,',len(I),'items, K',K)
    if "DS'" in Y: print("beside: DS' - DS",ci(Y["DS'"]-Y['DS']),"| mean of DS and DS' - CS",ci((Y['DS']+Y["DS'"])/2-Y['CS']))
    if K>1:                                                                        # p182, added before any pilot output: couples of one item share a trunk, so only the part of the variance that is not shared falls with K
        d=np.array([[Z[k,c,'DS']-Z[k,c,'CS'] if k in al else 0. for c in range(K)] for k in I]);C=np.cov(d.T);b=(C.sum()-np.trace(C))/K/(K-1);w=np.trace(C)/K-b;t=(3/196)**2*len(I);print(f'DS - CS a couple: variance shared inside an item {b:.4f} (bootstrap over items 95 %% [%.4f, %.4f]), not shared {w:.4f}; K for 3 points with it:'%tuple(np.percentile([(lambda C:(C.sum()-np.trace(C))/K/(K-1))(np.cov(d[rng.integers(0,len(I),len(I))].T)) for _ in range(4000)],[2.5,97.5])),'never, however many' if max(b,0)>=t else round(w/(t-max(b,0)),1))
    f=[(Z[k,c,'DS']!=Z[k,c,'CS'],Z[k,c,'DS']>Z[k,c,'CS']) for k in al for c in range(K)];fl=np.mean([x for x,_ in f]);print(f'one-sided pairs DS only {sum(y for _,y in f)}, CS only {sum(x and not y for x,y in f)}; flips from one trunk {fl:.3f}',"DS' / DS %.3f"%np.mean([Z[k,c,"DS'"]!=Z[k,c,'DS'] for k in al for c in range(K) if (k,c,"DS'") in Z]) if "DS'" in Y else '','| K for 3 points: 95 % interval, 80 % power',need(len(al),fl,len(I)))
if __name__=='__main__': power(*sys.argv[2:]) if sys.argv[1]=='power' else main(sys.argv[1],'local' in sys.argv)
