"""read434.py rows | read (host; step 434; frozen 2027-01-02 before any output). KOR logic .50, 208 items x 2 draws, one limit for all four cells: a text counts when it ended within wall409 + 128 new tokens (checked on all 110 memory-cut texts of Og and Ok)
DIRECT  D = Ot - Og (KV never cut, state falls as the method), by the limit: right, ended, right among texts both ended       INTERACTION I = (Ot - Og) - (Oz - Ok), right, paired by item and draw. Items resampled 20,000 times, 95 %
 EXCHANGE   right among both ended >= 3, lower end > 0, and I lower end > 0: an under-cap exchange of state cuts for KV cuts is tested
 KV ALONE   right among both ended >= 3, lower end > 0, I not: KV decision alone
 PARK       right by the limit, upper end < 3
 LENGTH     right by the limit >= 3 and lower end > 0 but not among both ended: no score claim (user 12-29)
 else OPEN: at most one stronger comparison, and only if it could change the next step
Forecast (lead): right +1.5, both ended +0.5, I about 0: OPEN or PARK"""
import json,sys,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';B=D+'E-0194/b/';SP=D+'E-0191/specs/'
def load(a,Q=None):
    o={}
    for t in '486':
        n=f'q179kp{t}{a}';P={r['rid']:r for r in json.load(open(SP+n+'.json'))['rows']};W=json.load(open(f'wall409_kp{t}.json'));c=0
        with open(B+n+'.jsonl') as f:
            for l in f: q=json.loads(l);r=P[q['rid']];assert q['seed']==r['seed'] and q['prompt_ids']==r['prompt_ids'];k=(r['meta']['item'],r['meta']['draw']);e=bool(q['stopped']) and len(q['gen'])<=W[str(len(q['prompt_ids']))]+128;o[k]=(e,Q is not None and e and Q[f'{a}#{k[0]}#{k[1]}']>0,q['gen'],t);c+=1
        assert c==len(P)
    assert len(o)==416;return o
if sys.argv[1]=='rows':
    import tokenizers;T=tokenizers.Tokenizer.from_file(D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json');U={q['id']:q for q in map(json.loads,open(B+'ref306b_T1.jsonl')) if q['level']=='logic'}
    with open(B+'kor434.rows.jsonl','x') as f:
        for (i,k),v in load('Ot').items(): f.write(json.dumps(dict(id=f'Ot#{i}#{k}',task='kor',level='logic',gold=U[i]['gold'],text=T.decode(v[2],skip_special_tokens=False)))+'\n')
    sys.exit()
Q={q['id']:q['value'] for n in('kor409_kp','kor432','kor434') for q in json.load(open(B+n+'.score.json'))};S={a:load(a,Q) for a in('Og','Ot','Ok','Oz')};I=sorted({k[0] for k in S['Og']});g=np.random.default_rng(434);J=g.integers(len(I),size=(20000,len(I)))
C=json.load(open(SP+'q179kp8Og.json'));m=lambda a,j:100*np.array([np.mean([S[a][i,k][j] for k in(0,1)]) for i in I],float);ci=lambda d:(d.mean(),*np.percentile(d[J].mean(1),(2.5,97.5)));s='%+.2f [%.2f, %.2f]'
for a,n in(('Og','the method'),('Ot','KV never cut, state falls'),('Ok','KV cut, state 8 bit'),('Oz','neither')): print(f'{n:26} right {m(a,1).mean():.1f} ended {m(a,0).mean():.1f}')
def both(a,b):
    u=[[100.*(S[a][i,k][1]-S[b][i,k][1]) for k in(0,1) if S[a][i,k][0] and S[b][i,k][0]] for i in I];x=np.array([sum(v) for v in u]);c=np.array([len(v) for v in u]);return (x.sum()/c.sum(),*np.percentile(x[J].sum(1)/c[J].sum(1),(2.5,97.5))),c.sum()
d=ci(m('Ot',1)-m('Og',1));e=ci(m('Ot',0)-m('Og',0));b,n=both('Ot','Og');x=ci(m('Ot',1)-m('Og',1)-m('Oz',1)+m('Ok',1));print('DIRECT right',s%d,'| ended',s%e,'| both ended',n,s%b);print('INTERACTION right',s%x)
for t in '486': z=[k for k in S['Og'] if S['Og'][k][3]==t];print({'4':'4K','8':'8K','6':'16K'}[t],len(z),'right %+.1f ended %+.1f'%tuple(100*np.mean([S['Ot'][k][j]*1.-S['Og'][k][j] for k in z]) for j in(1,0)))
c=b[0]>=3 and b[1]>0;print('VERDICT','EXCHANGE' if c and x[1]>0 else 'KV ALONE' if c else 'PARK' if d[2]<3 else 'LENGTH' if d[0]>=3 and d[1]>0 else 'OPEN')
