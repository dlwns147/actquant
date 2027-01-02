"""kor432.py rows | read (host; step 432, KOR logic .50): kp?Ok against the method kp?Og, both draws, 208 items; written before any score. Same rule as read432.py (M = 3, 95 %)"""
import json,sys,numpy as np
D='/data-store1/leesangjun/SSD/SJ/actquant_rloop/';B=D+'E-0194/b/';SP=D+'E-0191/specs/'
U={q['id']:q for q in map(json.loads,open(B+'ref306b_T1.jsonl')) if q['level']=='logic'}
def load(a):
    o={}
    for t in '468':
        n=f'q179kp{t}{a}';P={r['rid']:r for r in json.load(open(SP+n+'.json'))['rows']};c=0
        with open(B+n+'.jsonl') as f:
            for l in f: q=json.loads(l);r=P[q['rid']];assert q['seed']==r['seed'] and q['prompt_ids']==r['prompt_ids'];o[r['meta']['item'],r['meta']['draw']]=(t,q['gen'],bool(q['stopped']));c+=1
        assert c==len(P),n
    assert len(o)==416;return o
if sys.argv[1]=='rows':
    import tokenizers;T=tokenizers.Tokenizer.from_file(D+'models/q35_4b_w4awqclipstd_bf16/tokenizer.json')
    with open(B+'kor432.rows.jsonl','x') as f:
        for (i,k),(t,g,s) in load('Ok').items(): f.write(json.dumps(dict(id=f'Ok#{i}#{k}',task='kor',level='logic',gold=U[i]['gold'],text=T.decode(g,skip_special_tokens=False)))+'\n')
    sys.exit()
Q={q['id']:q['value'] for n in('kor409_kp','kor432') for q in json.load(open(B+n+'.score.json'))};S={a:{k:(x[2],x[2] and Q[f'{a}#{k[0]}#{k[1]}']>0,len(x[1])) for k,x in load(a).items()} for a in('Ok','Og')}
I=sorted({k[0] for k in S['Og']});m=lambda a,j:100*np.array([np.mean([S[a][i,k][j] for k in(0,1)]) for i in I],float);g=np.random.default_rng(432);J=g.integers(len(I),size=(20000,len(I)))
for a in S: print({'Ok':'state kept at 8 bit','Og':'the method'}[a],'right %.1f ended %.1f'%(m(a,1).mean(),m(a,0).mean()))
d=m('Ok',1)-m('Og',1);l,h=np.percentile(d[J].mean(1),(2.5,97.5));print('right %+.2f [%.2f, %.2f]'%(d.mean(),l,h),'| ended %+.1f'%(m('Ok',0)-m('Og',0)).mean(),'| alike in length',sum(S['Ok'][k][2]==S['Og'][k][2] for k in S['Og']),'of 416 |','NO COST' if h<3 else 'COST' if d.mean()>=3 and l>0 else 'OPEN')
b=[k for k in S['Og'] if S['Og'][k][0] and S['Ok'][k][0]];print('both ended',len(b),'right %+.1f'%(100*np.mean([float(S['Ok'][k][1])-S['Og'][k][1] for k in b])))
